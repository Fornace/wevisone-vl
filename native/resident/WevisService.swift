import CWevis
import Foundation
import Darwin

final class WevisOperation: @unchecked Sendable {
    let cancellation: OpaquePointer
    init() throws {
        guard let token = wevis_cancel_create() else { throw WevisError("allocation", "Cannot allocate cancellation flag") }
        cancellation = token
    }
    deinit { wevis_cancel_destroy(cancellation) }
    func cancel() { wevis_cancel_request(cancellation) }
    var cancelled: Bool { wevis_cancel_is_requested(cancellation) }
}

// One shared service per user. Imagineer and Eugeny both connect to the same socket; the first
// client that finds no live socket starts this process detached, and a second instance that
// loses the singleton lock exits at once. Each connection is read and admitted to the GPU on its
// own thread, so a request waiting for admission never holds up another; loading, GPU dispatch,
// decoder and joined cancellation stay serial on `work`. After idleSeconds without a request
// the process unloads, removes its socket and exits; the next client starts it again.
final class WevisService: @unchecked Sendable {
    static var defaultSocket: String {
        NSHomeDirectory() + "/Library/Application Support/WeVis/resident.sock"
    }

    let model: WevisResident
    let work = DispatchQueue(label: "wevisone.resident.serial", qos: .utility)
    let socketPath: String
    let externalGPULock: Bool
    let idleSeconds: Double
    private let state = NSLock()
    private var stopped = false
    private var operations: [UUID: WevisOperation] = [:]
    private let accepting = DispatchGroup()
    private let handlers = DispatchGroup()
    private var clients = Set<Int32>()
    private var listener: Int32 = -1
    private var inode: UInt64 = 0
    private var lastUse = ContinuousClock.now
    private var idle: DispatchSourceTimer?
    private var pressure: DispatchSourceMemoryPressure?

    init(release: URL, socket: String, externalGPULock: Bool, idleSeconds: Double) {
        model = WevisResident(releaseURL: release)
        socketPath = socket; self.externalGPULock = externalGPULock; self.idleSeconds = idleSeconds
    }

    // Singleton: the lock beside the socket is held for this process lifetime (the kernel
    // releases it at exit). Only the holder binds, so a socket path left by a dead holder is
    // stale and is replaced. Returns false when another live instance already serves.
    private func acquireSingleton() throws -> Bool {
        let fd = open(socketPath + ".lock", O_RDWR | O_CREAT | O_CLOEXEC, 0o600)
        guard fd >= 0 else { throw WevisError("socket", "Cannot open \(socketPath).lock: \(String(cString: strerror(errno)))") }
        let deadline = ContinuousClock.now.advanced(by: .seconds(15))
        while flock(fd, LOCK_EX | LOCK_NB) != 0 {
            guard errno == EWOULDBLOCK || errno == EINTR else { close(fd); throw WevisError("socket", "Singleton lock failed: \(String(cString: strerror(errno)))") }
            if Self.connectable(socketPath) { close(fd); return false }
            // The holder may be between removing its socket and exiting; wait for it.
            guard ContinuousClock.now < deadline else { close(fd); throw WevisError("socket", "Another instance holds \(socketPath).lock without serving") }
            usleep(50_000)
        }
        let pid = Data("\(getpid())\n".utf8)
        _ = ftruncate(fd, 0); _ = pid.withUnsafeBytes { pwrite(fd, $0.baseAddress, $0.count, 0) }
        singletonFD = fd
        return true
    }
    private var singletonFD: Int32 = -1

    static func connectable(_ path: String) -> Bool {
        let fd = Darwin.socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else { return false }
        defer { close(fd) }
        var address = sockaddr_un()
        let bytes = Array(path.utf8)
        guard bytes.count < MemoryLayout.size(ofValue: address.sun_path) else { return false }
        address.sun_family = sa_family_t(AF_UNIX)
        address.sun_len = UInt8(MemoryLayout<sockaddr_un>.size)
        withUnsafeMutableBytes(of: &address.sun_path) { $0.copyBytes(from: bytes + [0]) }
        return withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { Darwin.connect(fd, $0, socklen_t(MemoryLayout<sockaddr_un>.size)) }
        } == 0
    }

    private func openListener() throws {
        var s = stat()
        if lstat(socketPath, &s) == 0 {
            guard (s.st_mode & S_IFMT) == S_IFSOCK, s.st_uid == getuid(), unlink(socketPath) == 0 else {
                throw WevisError("socket_exists", "Refusing to replace \(socketPath): not a stale socket of this user")
            }
            fputs("WEVIS_STALE_SOCKET_REPLACED \(socketPath)\n", stderr)
        } else {
            guard errno == ENOENT else { throw WevisError("socket", String(cString: strerror(errno))) }
        }
        let bytes = Array(socketPath.utf8)
        var address = sockaddr_un()
        guard bytes.count < MemoryLayout.size(ofValue: address.sun_path) else { throw WevisError("socket", "Unix socket path is too long") }
        address.sun_family = sa_family_t(AF_UNIX)
        address.sun_len = UInt8(MemoryLayout<sockaddr_un>.size)
        withUnsafeMutableBytes(of: &address.sun_path) { dst in
            dst.copyBytes(from: bytes + [0])
        }
        let fd = Darwin.socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else { throw WevisError("socket", String(cString: strerror(errno))) }
        var installed = false
        defer { if !installed { close(fd) } }
        let bound = withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { bind(fd, $0, socklen_t(MemoryLayout<sockaddr_un>.size)) }
        }
        guard bound == 0 else { throw WevisError("socket", String(cString: strerror(errno))) }
        guard lstat(socketPath, &s) == 0 else { throw WevisError("socket", "Cannot inspect created socket") }
        inode = UInt64(s.st_ino)
        guard fcntl(fd, F_SETFL, O_NONBLOCK) == 0, chmod(socketPath, 0o600) == 0, listen(fd, 16) == 0 else {
            unlink(socketPath)
            throw WevisError("socket", String(cString: strerror(errno)))
        }
        listener = fd; installed = true
    }

    // Returns false when another instance already serves this socket.
    func serve() throws -> Bool {
        state.lock()
        defer { state.unlock() }
        guard !stopped else { throw WevisError("shutdown", "Service is shutting down") }
        let parent = URL(fileURLWithPath: socketPath).deletingLastPathComponent()
        try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        var s = stat()
        guard lstat(parent.path, &s) == 0, (s.st_mode & S_IFMT) == S_IFDIR, s.st_uid == getuid(), (s.st_mode & 0o077) == 0 else {
            throw WevisError("socket", "Socket parent must be an owned private directory: \(parent.path)")
        }
        guard try acquireSingleton() else { return false }
        try openListener()
        lastUse = .now
        let idle = DispatchSource.makeTimerSource(queue: work)
        let tick = min(idleSeconds, 15)
        idle.schedule(deadline: .now() + tick, repeating: tick)
        idle.setEventHandler { [weak self] in
            guard let self else { return }
            state.lock(); let busy = !clients.isEmpty || stopped; state.unlock()
            guard !busy, lastUse.duration(to: .now) >= .seconds(idleSeconds) else { return }
            fputs("WEVIS_IDLE_EXIT after \(Int(idleSeconds)) s\n", stderr)
            // shutdown() joins the work queue, so it runs off it.
            DispatchQueue.global(qos: .utility).async { self.shutdown(); exit(0) }
        }
        self.idle = idle; idle.resume()
        // Load now when the GPU is free, so a client that started this process finds the model
        // loading or ready. A busy GPU defers the load to the first request, which then loads
        // under its own lease instead of queueing every request behind a waiting preload.
        work.async { [self] in
            guard let op = try? WevisOperation() else { return }
            state.lock(); let key = UUID(); operations[key] = op; state.unlock()
            defer { state.lock(); operations.removeValue(forKey: key); state.unlock() }
            do {
                guard let lease = try gpuLease(op, peer: nil) else {
                    fputs("WEVIS_PRELOAD_DEFERRED GPU lock is busy\n", stderr); return
                }
                defer { Self.release(lease) }
                try model.load(cancellation: op.cancellation)
            } catch { fputs("WeVis preload failed: \(error)\n", stderr) }
            lastUse = .now
        }
        let pressure = DispatchSource.makeMemoryPressureSource(eventMask: [.warning, .critical], queue: work)
        pressure.setEventHandler { [weak self] in self?.model.unload() }
        self.pressure = pressure; pressure.resume()
        fputs("WEVIS_READY \(socketPath)\n", stderr)
        let fd = listener
        accepting.enter()
        DispatchQueue.global(qos: .utility).async { [self] in
            defer {
                state.lock()
                close(fd)
                if listener == fd { listener = -1 }
                state.unlock()
                accepting.leave()
            }
            while true {
                state.lock(); let done = stopped; state.unlock()
                if done { break }
                let client = accept(fd, nil, nil)
                if client < 0 {
                    let failure = errno
                    if failure == EINTR { continue }
                    if failure == EWOULDBLOCK || failure == EAGAIN {
                        usleep(20_000)
                        continue
                    }
                    state.lock(); let done = stopped; state.unlock()
                    if !done { fputs("WeVis accept failed: \(String(cString: strerror(failure)))\n", stderr) }
                    break
                }
                // Requests use blocking socket I/O with bounded read/write timeouts.
                guard fcntl(client, F_SETFL, 0) == 0 else {
                    fputs("WeVis client setup failed: \(String(cString: strerror(errno)))\n", stderr)
                    close(client)
                    continue
                }
                state.lock()
                if stopped { close(client); state.unlock(); break }
                clients.insert(client); handlers.enter()
                state.unlock()
                work.async { [self] in lastUse = .now }
                // Shutdown wakes every client, including a partially read request, and joins it.
                DispatchQueue.global(qos: .utility).async { [self] in handle(client); handlers.leave() }
            }
        }
        return true
    }

    func shutdown() {
        state.lock()
        if stopped { state.unlock(); return }
        stopped = true
        let current = Array(operations.values)
        // The accept loop and handle() own close. Wake their blocking I/O under the
        // same state lock that protects descriptor retirement, without an fd reuse race.
        if listener >= 0 { Darwin.shutdown(listener, SHUT_RDWR) }
        clients.forEach { Darwin.shutdown($0, SHUT_RDWR) }
        state.unlock()
        current.forEach { $0.cancel() }
        idle?.cancel(); pressure?.cancel()
        accepting.wait(); handlers.wait()
        work.sync { model.unload() }
        var s = stat()
        if lstat(socketPath, &s) == 0, UInt64(s.st_ino) == inode, s.st_uid == getuid(), (s.st_mode & S_IFMT) == S_IFSOCK {
            unlink(socketPath)
        }
    }

    struct GPULease { let fd: Int32; let mode: String }

    // The shared GPU lock: FORNACE_GPU_LOCK when it is an absolute path (a sandboxed app keeps
    // its own in its app group container), otherwise /tmp/fornace-gpu.lock.
    private static let gpuLockPath: String = {
        if let path = ProcessInfo.processInfo.environment["FORNACE_GPU_LOCK"], path.hasPrefix("/") { return path }
        return "/tmp/fornace-gpu.lock"
    }()

    // GPU admission, outside the serial queue. In externally locked verification the lock
    // holder's recorded pid must be this process group, plus a held flock; a request cannot
    // grant itself GPU ownership. Otherwise every pass re-reads the lock as it is now:
    //   free: the request takes it ("held");
    //   held, and the first line of the lock file is the pid or process group of the client or
    //   one of its ancestors: the request runs under that holder's lock ("lent");
    //   held by another request of this process: wait for it, one execution at most;
    //   held by anyone else: an untimed run, which goes without the lock while at least 40
    //   percent of memory is free ("shared"), and otherwise waits for one of these to change.
    // A request never waits on a session that has ended or on the client that started this
    // process. The load at start (peer nil) only ever takes a free lock; nil means busy.
    private func gpuLease(_ op: WevisOperation, peer: Int32?, id: String = "") throws -> GPULease? {
        let fd = open(Self.gpuLockPath, O_RDWR | O_CREAT | O_CLOEXEC, 0o666)
        guard fd >= 0 else { throw WevisError("gpu_lock", String(cString: strerror(errno))) }
        if externalGPULock {
            if flock(fd, LOCK_EX | LOCK_NB) == 0 {
                flock(fd, LOCK_UN); close(fd)
                throw WevisError("gpu_lock", "External GPU lock was not held")
            }
            guard errno == EWOULDBLOCK else { close(fd); throw WevisError("gpu_lock", "Cannot verify external flock") }
            let holder = Self.recordedHolder(fd)
            close(fd)
            // The recorded holder is this process group, or a process in it (a harness that
            // records the app it launched beside this service).
            guard let holder, holder == getpgrp() || getpgid(holder) == getpgrp() else {
                throw WevisError("gpu_lock", "External GPU lock does not belong to this process group")
            }
            return GPULease(fd: -1, mode: "external")
        }
        var waiting = false
        while true {
            if flock(fd, LOCK_EX | LOCK_NB) == 0 {
                let recorded = Data("\(getpid())\n\(ISO8601DateFormatter().string(from: Date()))\n".utf8)
                guard ftruncate(fd, 0) == 0,
                      recorded.withUnsafeBytes({ pwrite(fd, $0.baseAddress, $0.count, 0) }) == recorded.count else {
                    flock(fd, LOCK_UN); close(fd); throw WevisError("gpu_lock", "Cannot record GPU ownership")
                }
                return GPULease(fd: fd, mode: "held")
            }
            let failure = errno
            guard failure == EWOULDBLOCK || failure == EINTR else { close(fd); throw WevisError("gpu_lock", String(cString: strerror(failure))) }
            guard let peer else { close(fd); return nil }
            if failure == EWOULDBLOCK {
                let holder = Self.recordedHolder(fd)
                if let holder, Self.peer(peer, descendsFrom: holder) { close(fd); return GPULease(fd: -1, mode: "lent") }
                // This process as holder is another request here, which ends after one execution.
                if holder != getpid() {
                    let free = Self.memoryFreePercent()
                    if free >= 40 { close(fd); return GPULease(fd: -1, mode: "shared") }
                    if !waiting { waiting = true; fputs("WEVIS_GPU_WAIT \(id) memory_free=\(free)%\n", stderr) }
                }
            }
            if op.cancelled { close(fd); throw WevisError("cancelled", "Cancelled while waiting for GPU") }
            usleep(20_000)
        }
    }

    private static func release(_ lease: GPULease) {
        guard lease.fd >= 0 else { return }
        ftruncate(lease.fd, 0); flock(lease.fd, LOCK_UN); close(lease.fd)
    }

    // The lock file's first line as written by whoever holds the lock now: a pid or a process group.
    private static func recordedHolder(_ fd: Int32) -> Int32? {
        var bytes = [UInt8](repeating: 0, count: 128)
        let n = pread(fd, &bytes, bytes.count, 0)
        guard n > 0, let first = String(decoding: bytes.prefix(n), as: UTF8.self).split(separator: "\n").first,
              let holder = Int32(first), holder > 1 else { return nil }
        return holder
    }

    private static func peer(_ peer: Int32, descendsFrom holder: Int32) -> Bool {
        var pid: pid_t = 0
        var length = socklen_t(MemoryLayout<pid_t>.size)
        guard getsockopt(peer, SOL_LOCAL, LOCAL_PEERPID, &pid, &length) == 0 else { return false }
        for _ in 0..<64 where pid > 1 {
            if pid == holder || getpgid(pid) == holder { return true }
            var info = kinfo_proc()
            var size = MemoryLayout<kinfo_proc>.stride
            var mib: [Int32] = [CTL_KERN, KERN_PROC, KERN_PROC_PID, pid]
            guard sysctl(&mib, 4, &info, &size, nil, 0) == 0, size > 0 else { return false }
            pid = info.kp_eproc.e_ppid
        }
        return false
    }

    // The figure `memory_pressure` prints as "System-wide memory free percentage".
    private static func memoryFreePercent() -> Int32 {
        var level: Int32 = 0
        var size = MemoryLayout<Int32>.size
        return sysctlbyname("kern.memorystatus_level", &level, &size, nil, 0) == 0 ? level : 0
    }

    private func handle(_ fd: Int32) {
        var id = "", monitor: DispatchSourceRead?
        let monitorStopped = DispatchSemaphore(value: 0)
        defer {
            if let monitor { monitor.cancel(); monitorStopped.wait() }
            state.lock()
            clients.remove(fd)
            close(fd)
            state.unlock()
        }
        var noSigPipe: Int32 = 1
        var transportTimeout = timeval(tv_sec: Int(idleSeconds), tv_usec: 0)
        guard setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &noSigPipe, socklen_t(MemoryLayout<Int32>.size)) == 0,
              setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &transportTimeout, socklen_t(MemoryLayout<timeval>.size)) == 0,
              setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &transportTimeout, socklen_t(MemoryLayout<timeval>.size)) == 0 else {
            fputs("WeVis socket options failed: \(String(cString: strerror(errno)))\n", stderr)
            return
        }
        var uid: uid_t = 0, gid: gid_t = 0
        guard getpeereid(fd, &uid, &gid) == 0, uid == getuid() else { return }
        do {
            var bytes = Data(), chunk = [UInt8](repeating: 0, count: 1 << 20)
            while bytes.last != 0x0A {
                let n = Darwin.read(fd, &chunk, chunk.count)
                if n < 0, errno == EINTR { continue }
                guard n > 0 else { throw WevisError("transport", "Incomplete request") }
                bytes.append(contentsOf: chunk.prefix(n))
                guard bytes.count <= 64 * 1024 * 1024 else { throw WevisError("invalid_request", "Request exceeds 64 MiB transport limit") }
                // Only the bytes just read can hold the first newline; rescanning the whole
                // accumulated request each read was quadratic in the request size.
                if chunk.withUnsafeBufferPointer({ memchr($0.baseAddress!, 0x0A, n) != nil }) { break }
            }
            guard let newline = bytes.firstIndex(of: 0x0A), newline == bytes.index(before: bytes.endIndex),
                  let envelope = try JSONSerialization.jsonObject(with: bytes) as? [String: Any],
                  envelope["schema"] as? String == "wevisone-resident/v1", let suppliedID = envelope["id"] as? String,
                  !suppliedID.isEmpty, let request = envelope["request"] as? [String: Any] else {
                throw WevisError("invalid_request", "Expected one wevisone-resident/v1 envelope with id and request")
            }
            id = suppliedID
            let op = try WevisOperation(), key = UUID()
            // Tie the monitor to the fd-owning scope, not the success/error branch.
            // Drain it before the token or descriptor can be released on every path.
            defer {
                if let source = monitor {
                    source.cancel()
                    monitorStopped.wait()
                    monitor = nil
                }
            }
            state.lock()
            if stopped { state.unlock(); throw WevisError("shutdown", "Service is shutting down") }
            operations[key] = op; state.unlock()
            defer { state.lock(); operations.removeValue(forKey: key); state.unlock() }
            let readSource = DispatchSource.makeReadSource(fileDescriptor: fd, queue: .global(qos: .utility))
            readSource.setEventHandler {
                var byte: UInt8 = 0
                let n = recv(fd, &byte, 1, MSG_PEEK | MSG_DONTWAIT)
                if n >= 0 || (errno != EWOULDBLOCK && errno != EINTR) {
                    op.cancel() // disconnect or extra bytes: one operation per connection
                    readSource.cancel() // do not spin on an unread byte or repeated EOF
                }
            }
            readSource.setCancelHandler { monitorStopped.signal() }
            monitor = readSource; readSource.resume()
            if op.cancelled { throw WevisError("cancelled", "Client disconnected") }
            guard let lease = try gpuLease(op, peer: fd, id: id) else { throw WevisError("gpu_lock", "No GPU admission") }
            defer { Self.release(lease) }
            let response = try work.sync { () throws -> [String: Any] in
                if op.cancelled { throw WevisError("cancelled", "Client disconnected") }
                let prepared = try model.prepare(request, cancellation: op.cancellation)
                if op.cancelled { throw WevisError("cancelled", "Client disconnected during request preparation") }
                defer { lastUse = .now }
                fputs("WEVIS_OPERATION_BEGIN \(id) gpu=\(lease.mode)\n", stderr)
                var result = try model.execute(request, prepared: prepared, cancellation: op.cancellation)
                guard !op.cancelled else { throw WevisError("cancelled", "Operation joined after cancellation") }
                if var timing = result["timing"] as? [String: Any] { timing["gpu_lease"] = lease.mode; result["timing"] = timing }
                return result
            }
            try send(fd, ["schema": "wevisone-resident/v1", "id": id, "ok": true, "result": response])
        } catch {
            let failure = error as? WevisError
            let detail: [String: Any] = ["kind": failure?.kind ?? "runtime", "message": failure?.message ?? String(describing: error)]
            fputs("WeVis request \(id) failed: \(detail)\n", stderr)
            do { try send(fd, ["schema": "wevisone-resident/v1", "id": id, "ok": false, "error": detail]) }
            catch { fputs("WeVis error response failed: \(error)\n", stderr) }
        }
    }

    private func send(_ fd: Int32, _ object: [String: Any]) throws {
        var bytes = try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
        bytes.append(0x0A)
        try bytes.withUnsafeBytes { data in
            var offset = 0
            while offset < data.count {
                let n = Darwin.write(fd, data.baseAddress!.advanced(by: offset), data.count - offset)
                if n < 0, errno == EINTR { continue }
                guard n > 0 else { throw WevisError("transport", "Socket write failed: \(String(cString: strerror(errno)))") }
                offset += n
            }
        }
    }
}

@main struct WevisServiceMain {
    static func main() {
        do {
            let usage = WevisError("usage", "native-vision-mask-resident --release DIR [--socket PATH] [--idle-seconds=N] [--external-gpu-lock]")
            var args = Array(CommandLine.arguments.dropFirst())[...]
            var release: String?, socket = WevisService.defaultSocket, seconds = 900.0, external = false
            while let arg = args.popFirst() {
                switch arg {
                case "--release": guard let v = args.popFirst() else { throw usage }; release = v
                case "--socket": guard let v = args.popFirst(), v.hasPrefix("/") else { throw usage }; socket = v
                case "--external-gpu-lock": external = true
                default:
                    guard arg.hasPrefix("--idle-seconds="), let v = Double(arg.dropFirst("--idle-seconds=".count)),
                          v.isFinite, v > 0 else { throw usage }
                    seconds = v
                }
            }
            guard let release else { throw usage }
            let service = WevisService(release: URL(fileURLWithPath: release), socket: socket, externalGPULock: external, idleSeconds: seconds)
            let signalQueue = DispatchQueue(label: "wevisone.resident.signals")
            let signals = [SIGINT, SIGTERM].map { number -> DispatchSourceSignal in
                signal(number, SIG_IGN)
                let source = DispatchSource.makeSignalSource(signal: number, queue: signalQueue)
                source.setEventHandler(handler: { @Sendable in service.shutdown(); exit(128 + number) })
                source.resume(); return source
            }
            guard try service.serve() else {
                fputs("WEVIS_ALREADY_SERVING \(socket)\n", stderr)
                exit(0)
            }
            withExtendedLifetime(signals) { dispatchMain() }
        } catch {
            fputs("native-vision-mask-resident: \(error)\n", stderr)
            exit(1)
        }
    }
}

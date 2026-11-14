# Native Metal 4.1 WeVisOne-VL-2B resident runtime & 9.5M FP32 WeVisMaskDecoder.
# Reuses Imagineer's Qwen3-VL Metal kernel sources by reference (IMAGINEER_KERNELS).
CXX := xcrun --sdk macosx clang++
METAL := xcrun --sdk macosx metal
METALLIB := xcrun --sdk macosx metallib
SDK := $(shell xcrun --sdk macosx --show-sdk-path)
BUILD := build
IMAGINEER ?= $(HOME)/works/repos/imagineer-standalone
IMAGINEER_KERNELS := $(IMAGINEER)/Sources/ImagineerMetal/Kernels
CXXFLAGS := -arch arm64 -isysroot $(SDK) -std=c++17 -fobjc-arc -O2 -Wno-deprecated-declarations -DACCELERATE_NEW_LAPACK
FRAMEWORKS := -framework Foundation -framework Metal -framework MetalPerformancePrimitives -framework Accelerate -framework ImageIO -framework CoreGraphics -framework CoreFoundation
METALFLAGS := -std=metal4.1 -fmetal-math-mode=safe -fmetal-math-fp32-functions=precise -ffp-contract=off -I$(IMAGINEER_KERNELS)
TOKENIZER := $(IMAGINEER)/Sources/ImagineerTokenizer/TextBPETokenizer.swift
KERNEL_INPUTS := $(addprefix $(IMAGINEER_KERNELS)/,ImagineerPrimitives.metal ImagineerPrimitivesUtility.metal ImagineerTextBF16.metal ImagineerTextVisionPrimitives.metal ImagineerVisionPrimitives.metal ImagineerVisionReferencePrimitives.metal)
SWIFT_SOURCES := WevisSupport.swift WevisTokens.swift WevisResident.swift WevisCapture.swift WevisService.swift

all: $(BUILD)/native-vision-mask-resident $(BUILD)/wevisone-resident $(BUILD)/native_vision_mask.metallib $(BUILD)/wevis_kernels.metallib

$(BUILD)/native-vision-mask-resident: $(SWIFT_SOURCES) $(TOKENIZER) $(BUILD)/libwevis.a wevis_c_api.h module.modulemap
	xcrun swiftc -swift-version 6 -O $(SWIFT_SOURCES) $(TOKENIZER) -I. -L$(BUILD) -lwevis -lc++ $(FRAMEWORKS) -o $@

$(BUILD)/wevisone-resident: $(BUILD)/native-vision-mask-resident
	ln -f $< $@

$(BUILD):
	mkdir -p $@

$(BUILD)/wevis_decoder.o: wevis_decoder.mm wevis_decoder.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -c wevis_decoder.mm -o $@
$(BUILD)/wevis_vlm.o: wevis_vlm.mm wevis_vlm.h wevis_decoder.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -c wevis_vlm.mm -o $@

$(BUILD)/wevis_c_api.o: wevis_c_api.mm wevis_c_api.h wevis_vlm.h wevis_decoder.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -c wevis_c_api.mm -o $@

$(BUILD)/libwevis.a: $(BUILD)/wevis_decoder.o $(BUILD)/wevis_vlm.o $(BUILD)/wevis_c_api.o
	rm -f $@
	ar rcs $@ $^

lib: $(BUILD)/libwevis.a $(BUILD)/wevis_kernels.metallib

$(BUILD)/native_vision_mask.metallib: wevis_kernels.metal wevis_decoder_kernels.metal $(KERNEL_INPUTS) Makefile | $(BUILD)
	$(METAL) $(METALFLAGS) -c $< -o $(BUILD)/wevis_kernels.air
	$(METALLIB) $(BUILD)/wevis_kernels.air -o $@

$(BUILD)/wevis_kernels.metallib: $(BUILD)/native_vision_mask.metallib
	ln -f $< $@

.PHONY: all clean lib
clean:
	rm -rf $(BUILD)

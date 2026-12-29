// VideoToolbox's two super resolution scalers on RGB24 tiles of one size, for `apple.rs`.

#import <Accelerate/Accelerate.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <VideoToolbox/VideoToolbox.h>

// The formats the low-latency and the high-quality scaler take: NV12, and RGBA in half floats.
static const OSType kNV12 = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange;
static const OSType kRGBAHalf = kCVPixelFormatType_64RGBAHalf;
/// The only scale the high-quality scaler has.
static const int kQualityScale = 4;

@interface AppleSession : NSObject {
@public
    VTFrameProcessor *processor;
    bool quality;
    int scale;
    // The high-quality scaler reads the frame before and its output, so each has a second buffer
    // and the pair in use alternates.
    CVPixelBufferRef source[2], target[2];
    VTFrameProcessorFrame *previousSource, *previousTarget;
    vImage_ARGBToYpCbCr toYCbCr;
    vImage_YpCbCrToARGB toRGB;
    NSMutableData *argb;
    int64_t frame;
}
@end

@implementation AppleSession
- (void)dealloc {
    [processor endSession];
    for (int i = 0; i < 2; i++) {
        CVPixelBufferRelease(source[i]);
        CVPixelBufferRelease(target[i]);
    }
}
@end

static void describe(char *message, size_t length, NSString *text) {
    strlcpy(message, text.UTF8String, length);
}

static CVPixelBufferRef create_buffer(NSInteger width, NSInteger height, OSType format, NSDictionary *attributes) {
    CVPixelBufferRef buffer = NULL;
    CVPixelBufferCreate(NULL, width, height, format, (__bridge CFDictionaryRef)attributes, &buffer);
    if (buffer) {
        if (format == kNV12) CVBufferSetAttachment(buffer, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_709_2, kCVAttachmentMode_ShouldPropagate);
        CVBufferSetAttachment(buffer, kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_ITU_R_709_2, kCVAttachmentMode_ShouldPropagate);
        CVBufferSetAttachment(buffer, kCVImageBufferTransferFunctionKey, kCVImageBufferTransferFunction_ITU_R_709_2, kCVAttachmentMode_ShouldPropagate);
    }
    return buffer;
}

static vImage_Buffer plane(CVPixelBufferRef buffer, size_t index) {
    return (vImage_Buffer){
        .data = CVPixelBufferGetBaseAddressOfPlane(buffer, index),
        .height = CVPixelBufferGetHeightOfPlane(buffer, index),
        .width = CVPixelBufferGetWidthOfPlane(buffer, index),
        .rowBytes = CVPixelBufferGetBytesPerRowOfPlane(buffer, index),
    };
}

static vImage_Buffer packed(void *data, CVPixelBufferRef size, size_t channels) {
    size_t width = CVPixelBufferGetWidth(size);
    return (vImage_Buffer){ .data = data, .height = CVPixelBufferGetHeight(size), .width = width, .rowBytes = width * channels };
}

/// A frame of half-float RGBA as one plane of its channels.
static vImage_Buffer channels(CVPixelBufferRef buffer) {
    return (vImage_Buffer){
        .data = CVPixelBufferGetBaseAddress(buffer),
        .height = CVPixelBufferGetHeight(buffer),
        .width = CVPixelBufferGetWidth(buffer) * 4,
        .rowBytes = CVPixelBufferGetBytesPerRow(buffer),
    };
}

/// The high-quality scaler's settings, or nil for a size it does not take.
static VTSuperResolutionScalerConfiguration *quality_configuration(int width, int height) {
    if (!VTSuperResolutionScalerConfiguration.supported) return nil;
    return [[VTSuperResolutionScalerConfiguration alloc] initWithFrameWidth:width
                                                               frameHeight:height
                                                               scaleFactor:kQualityScale
                                                                 inputType:VTSuperResolutionScalerConfigurationInputTypeVideo
                                                        usePrecomputedFlow:NO
                                                     qualityPrioritization:VTSuperResolutionScalerConfigurationQualityPrioritizationNormal
                                                                  revision:VTSuperResolutionScalerConfiguration.defaultRevision];
}

/// Whether a scaler takes `width` by `height` frames at `scale`.
bool apple_supports(bool quality, int width, int height, int scale) {
    @autoreleasepool {
        if (quality) return quality_configuration(width, height) != nil;
        if (!VTLowLatencySuperResolutionScalerConfiguration.supported) return false;
        NSArray<NSNumber *> *scales = [VTLowLatencySuperResolutionScalerConfiguration supportedScaleFactorsForFrameWidth:width frameHeight:height];
        return [scales containsObject:@((float)scale)];
    }
}

/// Have macOS download the high-quality scaler's model for a size it takes, unless it is there,
/// calling `progress` with the share done, 0 to 1. False with the reason in `message` on failure.
bool apple_download(int width, int height, void (*progress)(void *, float), void *context, char *message, size_t length) {
    @autoreleasepool {
        VTSuperResolutionScalerConfiguration *configuration = quality_configuration(width, height);
        if (configuration.configurationModelStatus == VTSuperResolutionScalerConfigurationModelStatusReady) return true;
        dispatch_semaphore_t finished = dispatch_semaphore_create(0);
        __block NSError *failure = nil;
        [configuration downloadConfigurationModelWithCompletionHandler:^(NSError *error) {
            failure = error;
            dispatch_semaphore_signal(finished);
        }];
        do {
            progress(context, configuration.configurationModelPercentageAvailable);
        } while (dispatch_semaphore_wait(finished, dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC / 2)));
        if (failure) describe(message, length, failure.localizedDescription);
        return !failure;
    }
}

/// A session for tiles of a size `apple_supports` allows, or null with the reason in `message`.
void *apple_open(bool quality, int width, int height, int scale, char *message, size_t length) {
    @autoreleasepool {
        id<VTFrameProcessorConfiguration> configuration = quality
            ? (id<VTFrameProcessorConfiguration>)quality_configuration(width, height)
            : [[VTLowLatencySuperResolutionScalerConfiguration alloc] initWithFrameWidth:width frameHeight:height scaleFactor:scale];
        AppleSession *session = [AppleSession new];
        session->quality = quality;
        session->scale = scale;
        session->processor = [VTFrameProcessor new];
        NSError *error = nil;
        if (![session->processor startSessionWithConfiguration:configuration error:&error]) {
            describe(message, length, error.localizedDescription ?: @"the session did not start");
            return NULL;
        }
        int native = quality ? kQualityScale : scale;
        OSType format = quality ? kRGBAHalf : kNV12;
        bool ready = true;
        for (int i = 0; i < (quality ? 2 : 1); i++) {
            session->source[i] = create_buffer(width, height, format, configuration.sourcePixelBufferAttributes);
            session->target[i] = create_buffer(width * native, height * native, format, configuration.destinationPixelBufferAttributes);
            ready = ready && session->source[i] && session->target[i];
        }
        session->argb = [NSMutableData dataWithLength:(size_t)width * native * height * native * 4];
        vImage_YpCbCrPixelRange range = { 16, 128, 235, 240, 235, 16, 240, 16 };
        vImage_Error to = vImageConvert_ARGBToYpCbCr_GenerateConversion(
            kvImage_ARGBToYpCbCrMatrix_ITU_R_709_2, &range, &session->toYCbCr, kvImageARGB8888, kvImage420Yp8_CbCr8, kvImageNoFlags);
        vImage_Error from = vImageConvert_YpCbCrToARGB_GenerateConversion(
            kvImage_YpCbCrToARGBMatrix_ITU_R_709_2, &range, &session->toRGB, kvImage420Yp8_CbCr8, kvImageARGB8888, kvImageNoFlags);
        if (!ready || !session->argb || to || from) {
            describe(message, length, @"cannot set up its frame buffers");
            return NULL;
        }
        return (void *)CFBridgingRetain(session);
    }
}

/// Packed RGB24 into a frame, through `session->argb`.
static vImage_Error load(AppleSession *session, const uint8_t *input, CVPixelBufferRef frame) {
    const uint8_t order[4] = { 0, 1, 2, 3 };
    vImage_Buffer rgb = packed((void *)input, frame, 3), four = packed(session->argb.mutableBytes, frame, 4);
    if (session->quality) {
        vImage_Buffer bytes = four, halves = channels(frame);
        bytes.width *= 4;
        return vImageConvert_RGB888toRGBA8888(&rgb, NULL, 255, &four, false, kvImageNoFlags)
            ?: vImageConvert_Planar8toPlanar16F(&bytes, &halves, kvImageNoFlags);
    }
    vImage_Buffer luma = plane(frame, 0), chroma = plane(frame, 1);
    return vImageConvert_RGB888toARGB8888(&rgb, NULL, 255, &four, false, kvImageNoFlags)
        ?: vImageConvert_ARGB8888To420Yp8_CbCr8(&four, &luma, &chroma, &session->toYCbCr, order, kvImageNoFlags);
}

/// RGBA into packed RGB24 of half its size, each pixel the mean of four. The rows run on every
/// core: vImage's Lanczos took longer here than the scaler itself.
static void halve(const vImage_Buffer *from, uint8_t *output) {
    size_t width = from->width / 2, stride = from->rowBytes;
    const uint8_t *input = from->data;
    dispatch_apply(from->height / 2, DISPATCH_APPLY_AUTO, ^(size_t y) {
        const uint8_t *a = input + 2 * y * stride, *b = a + stride;
        uint8_t *to = output + y * width * 3;
        for (size_t x = 0; x < width; x++, a += 8, b += 8, to += 3)
            for (int c = 0; c < 3; c++) to[c] = (a[c] + a[c + 4] + b[c] + b[c + 4] + 2) / 4;
    });
}

/// A frame into packed RGB24, shrunk from the scaler's own scale to the session's.
static vImage_Error store(AppleSession *session, CVPixelBufferRef frame, uint8_t *output) {
    const uint8_t order[4] = { 0, 1, 2, 3 };
    vImage_Buffer rgb = packed(output, frame, 3), four = packed(session->argb.mutableBytes, frame, 4);
    if (!session->quality) {
        vImage_Buffer luma = plane(frame, 0), chroma = plane(frame, 1);
        return vImageConvert_420Yp8_CbCr8ToARGB8888(&luma, &chroma, &four, &session->toRGB, order, 255, kvImageNoFlags)
            ?: vImageConvert_ARGB8888toRGB888(&four, &rgb, kvImageNoFlags);
    }
    vImage_Buffer bytes = four, halves = channels(frame);
    bytes.width *= 4;
    vImage_Error failed = vImageConvert_Planar16FtoPlanar8(&halves, &bytes, kvImageNoFlags);
    if (failed || session->scale == kQualityScale) return failed ?: vImageConvert_RGBA8888toRGB888(&four, &rgb, kvImageNoFlags);
    halve(&four, output);
    return kvImageNoError;
}

/// Upscale one packed RGB24 tile into `output`; false with the reason in `message` on failure.
/// The high-quality scaler takes a session's tiles as frames of one video.
bool apple_run(void *handle, const uint8_t *input, uint8_t *output, char *message, size_t length) {
    @autoreleasepool {
        AppleSession *session = (__bridge AppleSession *)handle;
        int turn = session->quality ? session->frame % 2 : 0;
        CVPixelBufferRef source = session->source[turn], target = session->target[turn];

        CVPixelBufferLockBaseAddress(source, 0);
        vImage_Error failed = load(session, input, source);
        CVPixelBufferUnlockBaseAddress(source, 0);
        if (failed) {
            describe(message, length, [NSString stringWithFormat:@"cannot convert the input (vImage %zd)", failed]);
            return false;
        }

        CMTime time = CMTimeMake(session->frame++, 30);
        VTFrameProcessorFrame *from = [[VTFrameProcessorFrame alloc] initWithBuffer:source presentationTimeStamp:time];
        VTFrameProcessorFrame *to = [[VTFrameProcessorFrame alloc] initWithBuffer:target presentationTimeStamp:time];
        if (!from || !to) {
            describe(message, length, @"it refused the frame buffers");
            return false;
        }
        id<VTFrameProcessorParameters> parameters;
        if (session->quality) {
            VTSuperResolutionScalerParametersSubmissionMode mode = session->previousSource
                ? VTSuperResolutionScalerParametersSubmissionModeSequential
                : VTSuperResolutionScalerParametersSubmissionModeRandom;
            parameters = [[VTSuperResolutionScalerParameters alloc] initWithSourceFrame:from
                                                                         previousFrame:session->previousSource
                                                                   previousOutputFrame:session->previousTarget
                                                                           opticalFlow:nil
                                                                        submissionMode:mode
                                                                      destinationFrame:to];
            session->previousSource = from;
            session->previousTarget = to;
        } else {
            parameters = [[VTLowLatencySuperResolutionScalerParameters alloc] initWithSourceFrame:from destinationFrame:to];
        }
        NSError *error = nil;
        if (!parameters || ![session->processor processWithParameters:parameters error:&error]) {
            describe(message, length, error.localizedDescription ?: @"it failed on a frame");
            return false;
        }

        CVPixelBufferLockBaseAddress(target, kCVPixelBufferLock_ReadOnly);
        failed = store(session, target, output);
        CVPixelBufferUnlockBaseAddress(target, kCVPixelBufferLock_ReadOnly);
        if (failed) describe(message, length, [NSString stringWithFormat:@"cannot convert the output (vImage %zd)", failed]);
        return !failed;
    }
}

void apple_close(void *handle) {
    CFBridgingRelease(handle);
}

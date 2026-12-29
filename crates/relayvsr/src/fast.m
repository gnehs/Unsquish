// VideoToolbox's low-latency super resolution on RGB24 tiles of one size, for `fast.rs`.

#import <Accelerate/Accelerate.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <VideoToolbox/VideoToolbox.h>

// The scaler takes only this format, NV12.
static const OSType kFormat = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange;

@interface FastSession : NSObject {
@public
    VTFrameProcessor *processor;
    CVPixelBufferRef source, target;
    vImage_ARGBToYpCbCr toYCbCr;
    vImage_YpCbCrToARGB toRGB;
    NSMutableData *argb;
    int64_t frame;
}
@end

@implementation FastSession
- (void)dealloc {
    [processor endSession];
    CVPixelBufferRelease(source);
    CVPixelBufferRelease(target);
}
@end

static void describe(char *message, size_t length, NSString *text) {
    strlcpy(message, text.UTF8String, length);
}

static CVPixelBufferRef create_buffer(NSInteger width, NSInteger height, NSDictionary *attributes) {
    CVPixelBufferRef buffer = NULL;
    CVPixelBufferCreate(NULL, width, height, kFormat, (__bridge CFDictionaryRef)attributes, &buffer);
    if (buffer) {
        CVBufferSetAttachment(buffer, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_709_2, kCVAttachmentMode_ShouldPropagate);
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

/// Whether the scaler takes `width` by `height` frames at `scale`.
bool fast_supports(int width, int height, int scale) {
    @autoreleasepool {
        if (!VTLowLatencySuperResolutionScalerConfiguration.supported) return false;
        NSArray<NSNumber *> *scales = [VTLowLatencySuperResolutionScalerConfiguration supportedScaleFactorsForFrameWidth:width frameHeight:height];
        return [scales containsObject:@((float)scale)];
    }
}

/// A session for tiles of a size `fast_supports` allows, or null with the reason in `message`.
void *fast_open(int width, int height, int scale, char *message, size_t length) {
    @autoreleasepool {
        VTLowLatencySuperResolutionScalerConfiguration *configuration =
            [[VTLowLatencySuperResolutionScalerConfiguration alloc] initWithFrameWidth:width frameHeight:height scaleFactor:scale];
        FastSession *session = [FastSession new];
        session->processor = [VTFrameProcessor new];
        NSError *error = nil;
        if (![session->processor startSessionWithConfiguration:configuration error:&error]) {
            describe(message, length, error.localizedDescription ?: @"the session did not start");
            return NULL;
        }
        session->source = create_buffer(width, height, configuration.sourcePixelBufferAttributes);
        session->target = create_buffer(width * scale, height * scale, configuration.destinationPixelBufferAttributes);
        session->argb = [NSMutableData dataWithLength:(size_t)width * scale * height * scale * 4];
        vImage_YpCbCrPixelRange range = { 16, 128, 235, 240, 235, 16, 240, 16 };
        vImage_Error to = vImageConvert_ARGBToYpCbCr_GenerateConversion(
            kvImage_ARGBToYpCbCrMatrix_ITU_R_709_2, &range, &session->toYCbCr, kvImageARGB8888, kvImage420Yp8_CbCr8, kvImageNoFlags);
        vImage_Error from = vImageConvert_YpCbCrToARGB_GenerateConversion(
            kvImage_YpCbCrToARGBMatrix_ITU_R_709_2, &range, &session->toRGB, kvImage420Yp8_CbCr8, kvImageARGB8888, kvImageNoFlags);
        if (!session->source || !session->target || !session->argb || to || from) {
            describe(message, length, @"cannot set up its frame buffers");
            return NULL;
        }
        return (void *)CFBridgingRetain(session);
    }
}

/// Upscale one packed RGB24 tile into `output`; false with the reason in `message` on failure.
bool fast_run(void *handle, const uint8_t *input, uint8_t *output, char *message, size_t length) {
    @autoreleasepool {
        FastSession *session = (__bridge FastSession *)handle;
        const uint8_t order[4] = { 0, 1, 2, 3 };
        void *scratch = session->argb.mutableBytes;

        CVPixelBufferLockBaseAddress(session->source, 0);
        vImage_Buffer rgb = packed((void *)input, session->source, 3), argb = packed(scratch, session->source, 4);
        vImage_Buffer luma = plane(session->source, 0), chroma = plane(session->source, 1);
        vImage_Error failed = vImageConvert_RGB888toARGB8888(&rgb, NULL, 255, &argb, false, kvImageNoFlags)
            ?: vImageConvert_ARGB8888To420Yp8_CbCr8(&argb, &luma, &chroma, &session->toYCbCr, order, kvImageNoFlags);
        CVPixelBufferUnlockBaseAddress(session->source, 0);
        if (failed) {
            describe(message, length, [NSString stringWithFormat:@"cannot convert the input (vImage %zd)", failed]);
            return false;
        }

        CMTime time = CMTimeMake(session->frame++, 30);
        VTFrameProcessorFrame *from = [[VTFrameProcessorFrame alloc] initWithBuffer:session->source presentationTimeStamp:time];
        VTFrameProcessorFrame *to = [[VTFrameProcessorFrame alloc] initWithBuffer:session->target presentationTimeStamp:time];
        if (!from || !to) {
            describe(message, length, @"it refused the frame buffers");
            return false;
        }
        NSError *error = nil;
        VTLowLatencySuperResolutionScalerParameters *parameters =
            [[VTLowLatencySuperResolutionScalerParameters alloc] initWithSourceFrame:from destinationFrame:to];
        if (![session->processor processWithParameters:parameters error:&error]) {
            describe(message, length, error.localizedDescription ?: @"it failed on a frame");
            return false;
        }

        CVPixelBufferLockBaseAddress(session->target, kCVPixelBufferLock_ReadOnly);
        rgb = packed(output, session->target, 3), argb = packed(scratch, session->target, 4);
        luma = plane(session->target, 0), chroma = plane(session->target, 1);
        failed = vImageConvert_420Yp8_CbCr8ToARGB8888(&luma, &chroma, &argb, &session->toRGB, order, 255, kvImageNoFlags)
            ?: vImageConvert_ARGB8888toRGB888(&argb, &rgb, kvImageNoFlags);
        CVPixelBufferUnlockBaseAddress(session->target, kCVPixelBufferLock_ReadOnly);
        if (failed) describe(message, length, [NSString stringWithFormat:@"cannot convert the output (vImage %zd)", failed]);
        return !failed;
    }
}

void fast_close(void *handle) {
    CFBridgingRelease(handle);
}

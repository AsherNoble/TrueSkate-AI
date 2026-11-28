#import "VideoSample.h"
#import <CoreVideo/CoreVideo.h>

static const size_t width=414, height=896;

static void releaseBytes(void *context, const void *base) { free((void *)base); }

static CVPixelBufferRef whiteBuffer(BOOL backed) {
    CVPixelBufferRef buffer=NULL;
    if (backed) {
        NSDictionary *options=@{(__bridge NSString *)kCVPixelBufferIOSurfacePropertiesKey:@{}};
        if (CVPixelBufferCreate(NULL,width,height,kCVPixelFormatType_32BGRA,
                                (__bridge CFDictionaryRef)options,&buffer)!=0) return NULL;
    } else {
        NSCAssert(CVPixelBufferCreateWithBytes(NULL,width,height,kCVPixelFormatType_32BGRA,
            calloc(height,width*4),width*4,releaseBytes,NULL,NULL,&buffer)==0, @"create local buffer");
    }
    NSCAssert(CVPixelBufferLockBaseAddress(buffer,0)==0, @"lock for filling");
    memset(CVPixelBufferGetBaseAddress(buffer),255,CVPixelBufferGetBytesPerRow(buffer)*height);
    CVPixelBufferUnlockBaseAddress(buffer,0);
    return buffer;
}

static CMSampleBufferRef makeSample(BOOL backed) {
    CVPixelBufferRef image=whiteBuffer(backed);
    if (!image) return NULL;
    CMVideoFormatDescriptionRef format=NULL;
    NSCAssert(CMVideoFormatDescriptionCreateForImageBuffer(NULL,image,&format)==0, @"format");
    CMSampleBufferRef sample=NULL;
    CMSampleTimingInfo timing={backed ? CMTimeMake(1,60) : kCMTimeInvalid,
                               CMTimeMakeWithEpoch(123456789,1000000,19),kCMTimeInvalid};
    NSCAssert(CMSampleBufferCreateReadyWithImageBuffer(NULL,image,format,&timing,&sample)==0, @"sample");
    NSCAssert(CMSampleBufferSetOutputPresentationTimeStamp(sample,CMTimeMake(234567,48000))==0, @"output PTS");
    CFRelease(format);
    CVPixelBufferRelease(image);
    return sample;
}

static NSDictionary *makeFields(BOOL backed, NSNumber *orientation) {
    CMSampleBufferRef sample=makeSample(backed);
    if (!sample) return nil;
    NSDictionary *fields=XR2VideoSample(sample,orientation,123456.125);
    CFRelease(sample);
    return fields;
}

static void writePacket(NSDictionary *fields, NSUInteger seq) {
    NSString *key=[@"a" stringByPaddingToLength:32 withString:@"a" startingAtIndex:0];
    NSData *bytes=XR2PacketData(fields,key,@"12345678-1234-1234-1234-123456789abc",seq);
    fwrite(bytes.bytes,1,bytes.length,stdout);
    fputc('\n',stdout);
}

int main(int argc, char **argv) { @autoreleasepool {
    if (argc==2 && !strcmp(argv[1],"attachments")) {
        CMSampleBufferRef sample=makeSample(NO);
        CMSetAttachment(sample,CFSTR("FrameDisplayTime"),(__bridge CFNumberRef)@123,kCMAttachmentMode_ShouldPropagate);
        CMSetAttachment(sample,CFSTR("Note"),CFSTR("not exported"),kCMAttachmentMode_ShouldPropagate);
        for (NSDictionary *packet in XR2TimingAttachments(sample)) writePacket(packet,31);
        CFRelease(sample);
        return 0;
    }
    if (argc==2 && !strcmp(argv[1],"delayed")) {
        CMSampleBufferRef sample=makeSample(NO);
        // Warm the framework before measuring the one callback.
        XR2VideoSample(sample,@1,100.);
        double begin=NSProcessInfo.processInfo.systemUptime;
        NSDictionary *early=XR2VideoSample(sample,@1,begin);
        double end=NSProcessInfo.processInfo.systemUptime;
        CVPixelBufferRef buffer=CMSampleBufferGetImageBuffer(sample);
        CVPixelBufferLockBaseAddress(buffer,0);
        memset(CVPixelBufferGetBaseAddress(buffer),32,CVPixelBufferGetBytesPerRow(buffer)*height);
        CVPixelBufferUnlockBaseAddress(buffer,0);
        NSDictionary *late=XR2DelayedRead(sample,@1,begin,begin,end,2,begin+60.);
        writePacket(early,5);
        writePacket(late,5);
        writePacket(XR2DelayedRead(sample,@1,begin-.1,begin-.1,begin-.09,10,begin+60.),6);
        writePacket(XR2DelayedRead(sample,@1,begin,begin,end,10,begin+.001),7);
        NSMutableDictionary *largest=[late mutableCopy];
        NSArray *time=@[@(INT64_MIN),@(INT32_MIN),@(UINT32_MAX),@(INT64_MIN)];
        NSNumber *wide=@(1.234567890123456e+123);
        [largest addEntriesFromDictionary:@{@"status":@"overran",@"source_pts":time,
            @"read_uptimes_s":@[wide,wide,wide,wide],@"cells":early[@"cells"],
            @"surface":@[@(UINT32_MAX),@(UINT32_MAX),@(UINT32_MAX)]}];
        writePacket(largest,NSUIntegerMax);
        CFRelease(sample);
        return 0;
    }
    if (argc==2 && !strcmp(argv[1],"surface")) {
        NSDictionary *backed=makeFields(YES,nil);
        if (!backed) return 77; // A sandboxed Mac may have no IOSurface allocation service.
        writePacket(backed,1);
        return 0;
    }
    NSDictionary *local=makeFields(NO,@1);
    writePacket(local,2);
    writePacket(makeFields(NO,@9),3);
    // Exercise maximum decimal field widths with a slash-heavy white fingerprint.
    NSMutableDictionary *large=[local mutableCopy];
    NSArray *time=@[@(INT64_MIN), @(INT32_MIN), @(UINT32_MAX), @(INT64_MIN)];
    [large addEntriesFromDictionary:@{
        @"pts":@(INT64_MIN), @"scale":@(INT32_MAX), @"flags":@(UINT32_MAX), @"epoch":@(INT64_MIN),
        @"output_pts":time, @"duration":time, @"callback_uptime_s":@(1.234567890123456e+123),
        @"format":@(UINT32_MAX), @"size":@[@(SIZE_MAX),@(SIZE_MAX)],
        @"surface":@[@(UINT32_MAX),@(UINT32_MAX),@(UINT32_MAX)]}];
    writePacket(large,NSUIntegerMax);
    return 0;
} }

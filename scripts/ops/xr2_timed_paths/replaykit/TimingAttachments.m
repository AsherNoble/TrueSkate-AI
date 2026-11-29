#import "VideoSample.h"
#import <CoreVideo/CoreVideo.h>
#import <IOSurface/IOSurfaceRef.h>
#import <math.h>

// Inspect the framework objects supplied to this extension. Preserve structural
// keys and numeric clock/identity fields. Text, image bytes and other payloads
// never enter the diagnostic. Split source scopes into small independent packets.
static NSDictionary *fields(NSDictionary *input) {
    NSMutableDictionary *out=[NSMutableDictionary dictionary];
    NSMutableCharacterSet *allowed=[NSCharacterSet.alphanumericCharacterSet mutableCopy];
    [allowed addCharactersInString:@"_.-"];
    for (id key in input) {
        if (![key isKindOfClass:NSString.class] || [key length]>80 ||
            [key rangeOfCharacterFromSet:allowed.invertedSet].location!=NSNotFound) continue;
        id value=input[key];
        BOOL timing=NO;
        for (NSString *word in @[@"time",@"swap",@"display",@"surface",@"sequence",@"frame",@"seed",@"vblank"]) {
            if ([key rangeOfString:word options:NSCaseInsensitiveSearch].location!=NSNotFound) timing=YES;
        }
        out[key]=NSNull.null;
        if (!timing) continue;
        if ([value isKindOfClass:NSNumber.class] && isfinite([value doubleValue])) out[key]=value;
        if ([value isKindOfClass:NSDictionary.class]) {
            CMTime t=CMTimeMakeFromDictionary((__bridge CFDictionaryRef)value);
            if (CMTIME_IS_NUMERIC(t)) out[key]=@[@(t.value),@(t.timescale),@(t.flags),@(t.epoch)];
        }
    }
    return out;
}

NSArray<NSDictionary *> *XR2TimingAttachments(CMSampleBufferRef sample) {
    CVImageBufferRef image=CMSampleBufferGetImageBuffer(sample);
    IOSurfaceRef surface=image ? CVPixelBufferGetIOSurface(image) : NULL;
    NSArray *each=(__bridge NSArray *)CMSampleBufferGetSampleAttachmentsArray(sample,false);
    NSDictionary *raw=@{
        @"bufferPropagated":CFBridgingRelease(CMCopyDictionaryOfAttachments(NULL,sample,kCMAttachmentMode_ShouldPropagate)) ?: @{},
        @"bufferLocal":CFBridgingRelease(CMCopyDictionaryOfAttachments(NULL,sample,kCMAttachmentMode_ShouldNotPropagate)) ?: @{},
        @"sample":each.firstObject ?: @{},
        @"imagePropagated":image ? (CFBridgingRelease(CVBufferCopyAttachments(image,kCVAttachmentMode_ShouldPropagate)) ?: @{}) : @{},
        @"imageLocal":image ? (CFBridgingRelease(CVBufferCopyAttachments(image,kCVAttachmentMode_ShouldNotPropagate)) ?: @{}) : @{},
        @"surface":surface ? (CFBridgingRelease(IOSurfaceCopyAllValues(surface)) ?: @{}) : @{}
    };
    NSMutableArray *rows=[NSMutableArray array];
    for (NSString *scope in raw) {
        NSDictionary *items=fields(raw[scope]);
        NSArray *keys=[items.allKeys sortedArrayUsingSelector:@selector(compare:)];
        NSMutableDictionary *chunk=[NSMutableDictionary dictionary];
        NSUInteger count=0;
        for (NSString *key in keys) {
            chunk[key]=items[key];
            if (chunk.count==6) {
                [rows addObject:@{@"kind":@"timing_attachments",@"scope":scope,@"part":@(count++),@"values":[chunk copy]}];
                [chunk removeAllObjects];
            }
        }
        if (chunk.count || !count)
            [rows addObject:@{@"kind":@"timing_attachments",@"scope":scope,@"part":@(count),@"values":[chunk copy]}];
    }
    return rows;
}

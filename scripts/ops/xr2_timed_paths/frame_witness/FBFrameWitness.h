// Included by the staged WDA screenshot handler. Runs inside the iOS XCTest runner.
#import <XCTest/XCTest.h>
#import "FBRouteRequest.h"
#import "FBScreenRecordingContainer.h"

static id<FBResponsePayload> FBFrameWitnessError(NSString *message)
{
  return FBResponseWithStatus([FBCommandStatus invalidArgumentErrorWithMessage:message traceback:nil]);
}

static id<FBResponsePayload> FBFrameWitness(FBRouteRequest *request)
{
  NSDictionary *args = request.arguments;
  NSString *run = args[@"run"];
  NSString *bundle = args[@"bundleId"];
  NSNumber *count = args[@"count"];
  NSString *uuid = args[@"recording_uuid"];
  NSUUID *requested = [uuid isKindOfClass:NSString.class] ? [[NSUUID alloc] initWithUUIDString:uuid] : nil;
  if (![run isKindOfClass:NSString.class] || !run.length || run.length > 128
      || ![bundle isKindOfClass:NSString.class] || !bundle.length || bundle.length > 255
      || ![count isKindOfClass:NSNumber.class] || count.intValue < 1 || count.intValue > 8
      || count.doubleValue != count.intValue || requested == nil) {
    return FBFrameWitnessError(@"Expected run, foreground bundleId, recording_uuid and 1 to 8 screenshots");
  }
  NSString *active = [FBScreenRecordingContainer.sharedInstance toDictionary][@"uuid"];
  if (![requested.UUIDString isEqualToString:active]) {
    return FBFrameWitnessError(@"Expected recording is not active on this runner");
  }
  XCUIApplication *app = [[XCUIApplication alloc] initWithBundleIdentifier:bundle];
  if (app.state != XCUIApplicationStateRunningForeground) {
    return FBFrameWitnessError(@"Expected app is not foreground");
  }

  NSMutableArray<XCUIScreenshot *> *images = [NSMutableArray array];
  NSMutableArray *stamps = [NSMutableArray array];
  NSProcessInfo *clock = NSProcessInfo.processInfo;
  XCUIScreen *screen = XCUIScreen.mainScreen;
  NSTimeInterval deadline = clock.systemUptime + 1.5;
  for (NSInteger i = 0; i < count.integerValue && clock.systemUptime < deadline; ++i) {
    NSTimeInterval start = clock.systemUptime;
    XCUIScreenshot *image = [screen screenshot];
    NSTimeInterval end = clock.systemUptime;
    [images addObject:image];
    [stamps addObject:@{@"start_uptime_s": @(start), @"end_uptime_s": @(end)}];
  }
  if (app.state != XCUIApplicationStateRunningForeground ||
      ![active isEqualToString:[FBScreenRecordingContainer.sharedInstance toDictionary][@"uuid"]]) {
    return FBFrameWitnessError(@"Foreground or recording changed during screenshot burst");
  }

  // Keep image conversion, base64 and the network outside the sampling loop.
  NSMutableArray *shots = [NSMutableArray array];
  for (NSUInteger i = 0; i < images.count; ++i) {
    @autoreleasepool {
      NSData *png = images[i].PNGRepresentation;
      if (png.length == 0) {
        return FBFrameWitnessError(@"Missing native screenshot pixels");
      }
      NSMutableDictionary *row = [stamps[i] mutableCopy];
      row[@"png_base64"] = [png base64EncodedStringWithOptions:0];
      [shots addObject:row];
    }
  }
  return FBResponseWithObject(@{
    @"schema": @"xr2-device-screenshot-burst-v1", @"clock": @"device-system-uptime",
    @"capture": @"XCUIScreen.main.screenshot", @"recording_uuid": active,
    @"run": run, @"bundleId": bundle, @"shots": shots
  });
}

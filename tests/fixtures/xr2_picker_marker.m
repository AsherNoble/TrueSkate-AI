// Exercise the production URL handler and lifecycle on local UIKit with a recorder spy.
#define main timeline_application_main
#import "../../scripts/ops/xr2_touch_timeline/main.m"
#undef main

@interface PhoneState : NSObject
@property(nonatomic) UIApplicationState applicationState;
@property(nonatomic) BOOL idleTimerDisabled;
@end
@implementation PhoneState
@end

@interface RecordingView : NSObject
@property(nonatomic,strong) CADisplayLink *link;
@property(nonatomic,strong) NSMutableArray *events;
@end
@implementation RecordingView
- (id)log { return self; }
- (void)row:(NSDictionary *)value { [self.events addObject:value[@"kind"]]; }
- (void)tick:(CADisplayLink *)link {}
- (BOOL)becomeFirstResponder { return YES; }
@end

@interface MarkerApp : App
@property(nonatomic,strong) RecordingView *spy;
@property(nonatomic) NSUInteger starts;
@end
@implementation MarkerApp
- (void)installTimelineForRun:(NSString *)run token:(NSString *)token fromPicker:(BOOL)picker {
    NSCAssert(picker && [run isEqualToString:@"run_test-01"] && privateHex(token),@"wrong timeline started");
    self.starts++;
    self.spy=[RecordingView new];
    self.spy.events=[NSMutableArray new];
    self.receiver=(TimelineView *)(id)self.spy;
}
@end

int main(int argc, char **argv) {
    @autoreleasepool {
        NSString *mode=@(argv[1]);
        NSString *valid=@"trueskate-timeline://marker/start?nonce=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa&run=run_test-01&token=bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
        PhoneState *state=[PhoneState new];
        state.applicationState=[mode isEqual:@"deferred"]?UIApplicationStateInactive:UIApplicationStateActive;
        UIApplication *phone=(UIApplication *)(id)state;
        MarkerApp *app=[MarkerApp new];
        [app configurePickerForLaunch:[mode isEqual:@"cold"]?@{UIApplicationLaunchOptionsURLKey:[NSURL URLWithString:valid]}:@{}];
        BOOL (^deliver)(NSString *)=^BOOL(NSString *url) {
            return [app application:phone openURL:[NSURL URLWithString:url] options:@{}];
        };
        if (![mode isEqual:@"deferred"] && ![mode isEqual:@"active"]) {
            NSCAssert(!deliver(valid) && app.starts==0 && !app.pendingRun,@"accepted an unarmed, non-Metal or cold picker");
            return 0;
        }
        for (NSArray *pair in @[@[@"trueskate-timeline:",@"other:"], @[@"//marker/",@"//other/"], @[@"/start?",@"/arm?"],
                 @[@"//marker/",@"//user@marker/"], @[@"//marker/",@"//marker:99/"], @[@"nonce=a",@"nonce=b"],
                 @[@"run=run_test-01",@"run="], @[@"run=run_test-01",@"run=x/y"], @[@"token=b",@"token=B"],
                 @[@"token=b",@"token=%62"], @[@"token=",@"run="], @[@"&run=",@"&other=x&run="]]) {
            NSString *bad=[valid stringByReplacingOccurrencesOfString:pair[0] withString:pair[1]];
            NSCAssert(!deliver(bad),@"malformed URL accepted");
        }
        NSCAssert(!deliver([valid stringByAppendingString:@"#extra"]),@"fragment accepted");
        NSCAssert(deliver(valid) && !deliver(valid),@"one valid transition required");
        if (state.applicationState==UIApplicationStateInactive) {
            NSCAssert(!app.starts && !app.receiver && app.pendingRun,@"logging started before foreground");
            [app applicationWillResignActive:phone];
            state.applicationState=UIApplicationStateActive;
        }
        [app applicationDidBecomeActive:phone];
        [app applicationDidBecomeActive:phone];
        [app applicationWillResignActive:phone];
        [app applicationWillResignActive:phone];
        [app applicationDidBecomeActive:phone];
        [app applicationWillResignActive:phone];
        NSArray *expected=@[@"active",@"inactive",@"active",@"inactive"];
        NSCAssert(app.starts==1 && [app.spy.events isEqual:expected] && !app.presentsBroadcastPicker,@"incorrect timeline lifecycle (%lu, %@, %d)",(unsigned long)app.starts,app.spy.events,app.presentsBroadcastPicker);
    }
    return 0;
}

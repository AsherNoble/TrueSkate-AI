#import "TimelineClock.h"
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/socket.h>
#include <unistd.h>

static BOOL safeNonce(id value) {
    if (![value isKindOfClass:NSString.class] || [value length] < 1 || [value length] > 96) return NO;
    NSCharacterSet *allowed = [NSCharacterSet characterSetWithCharactersInString:
        @"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.:"];
    return [value rangeOfCharacterFromSet:allowed.invertedSet].location == NSNotFound;
}

@implementation TimelineClock {
    NSString *_run, *_token;
    dispatch_queue_t _queue;
    dispatch_source_t _source;
    BOOL _foreground;
    void (^_state)(NSString *, int);
}

- (instancetype)initWithRun:(NSString *)run token:(NSString *)token
                      state:(void (^)(NSString *, int))state {
    if ((self = [super init])) {
        _run = [run copy]; _token = [token copy]; _state = [state copy];
        _queue = dispatch_queue_create("timeline.clock", DISPATCH_QUEUE_SERIAL);
    }
    return self;
}

- (void)setForeground:(BOOL)foreground {
    dispatch_async(_queue, ^{
        self->_foreground = foreground;
        if (foreground) [self openIfNeeded];
        else if (self->_source) dispatch_source_cancel(self->_source);
    });
}

- (void)openIfNeeded {
    if (!_foreground || _source) return;
    int fd = socket(AF_INET6, SOCK_DGRAM, 0);
    if (fd < 0) { _state(@"socket_failed", errno); return; }
    int off = 0;
    struct sockaddr_in6 address = {.sin6_len=sizeof(address), .sin6_family=AF_INET6,
                                   .sin6_port=htons(39817), .sin6_addr=IN6ADDR_ANY_INIT};
    if (setsockopt(fd, IPPROTO_IPV6, IPV6_V6ONLY, &off, sizeof(off)) ||
        fcntl(fd, F_SETFL, O_NONBLOCK) ||
        bind(fd, (struct sockaddr *)&address, sizeof(address))) {
        int error = errno; close(fd); _state(@"bind_failed", error); return;
    }
    _source = dispatch_source_create(DISPATCH_SOURCE_TYPE_READ, fd, 0, _queue);
    dispatch_source_set_event_handler(_source, ^{
        if (self->_foreground) [self receiveOn:fd];
    });
    dispatch_source_set_cancel_handler(_source, ^{
        close(fd); self->_source = nil;
        self->_state(@"closed", 0);
        [self openIfNeeded];
    });
    dispatch_resume(_source);
    _state(@"listening", 0);
}

- (void)receiveOn:(int)fd {
    for (int packet=0; packet<16; packet++) {
        uint8_t bytes[1025];
        struct sockaddr_storage peer;
        socklen_t length = sizeof(peer);
        ssize_t n = recvfrom(fd, bytes, sizeof(bytes), 0, (struct sockaddr *)&peer, &length);
        double t2 = NSProcessInfo.processInfo.systemUptime;
        if (n < 0) return;
        if (n == 0 || n > 1024) continue;
        @autoreleasepool {
            NSData *data = [NSData dataWithBytesNoCopy:bytes length:(NSUInteger)n freeWhenDone:NO];
            id request = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
            if (![request isKindOfClass:NSDictionary.class] || ![request[@"v"] isEqual:@1] ||
                ![request[@"run"] isEqual:_run] || ![request[@"token"] isEqual:_token] ||
                !safeNonce(request[@"nonce"]) || ![request[@"seq"] isKindOfClass:NSNumber.class]) continue;
            NSNumber *seq = request[@"seq"];
            if (seq.longLongValue < 0 || seq.longLongValue > 2147483647 ||
                seq.doubleValue != (double)seq.longLongValue) continue;
            char response[420];
            const char *run = _run.UTF8String;
            const char *nonce = [request[@"nonce"] UTF8String];
            long long index = seq.longLongValue;
            double t3 = NSProcessInfo.processInfo.systemUptime;
            int size = snprintf(response, sizeof(response),
                "{\"v\":1,\"run\":\"%s\",\"seq\":%lld,\"nonce\":\"%s\",\"t2_uptime_s\":%.9f,\"t3_uptime_s\":%.9f}",
                run, index, nonce, t2, t3);
            if (size > 0 && (size_t)size < sizeof(response))
                sendto(fd,response,(size_t)size,0,(struct sockaddr *)&peer,length);
        }
    }
}
@end

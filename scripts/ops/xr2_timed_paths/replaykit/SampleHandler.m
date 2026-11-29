#import <ReplayKit/ReplayKit.h>
#import "VideoSample.h"
#import <arpa/inet.h>
#import <sys/socket.h>
#import <unistd.h>

@interface SampleHandler : RPBroadcastSampleHandler
@end

@implementation SampleHandler {
    int _socket;
    NSDictionary *_config;
    NSString *_stream;
    NSUInteger _seq;
    NSUInteger _packetEncodingFailures;
    NSUInteger _sendFailures;
    NSUInteger _delayMs, _delayedAttempts, _delayedSent, _delayedEncodeFailures, _delayedSendFailures;
    double _started;
    double _lastAnnouncement;
    NSData *_startPacket;
    BOOL _finished;
    dispatch_source_t _limit;
}

- (void)emit:(NSDictionary *)data {
    NSData *packet=XR2PacketData(data,_config[@"key"],_stream,_seq++);
    if (!packet.length || packet.length>=1472) {
        _packetEncodingFailures++;
        return;
    }
    if ([data[@"kind"] isEqual:@"start"]) _startPacket=packet;
    if (send(_socket,packet.bytes,packet.length,MSG_DONTWAIT)<0) _sendFailures++;
    if ([data[@"kind"] isEqual:@"end"]) send(_socket,packet.bytes,packet.length,MSG_DONTWAIT);
}

- (void)finish:(NSString *)reason {
    @synchronized(self) {
        if (_finished) return;
        _finished=YES;
        if (_limit) dispatch_source_cancel(_limit);
        if (_socket>=0) {
            NSMutableDictionary *end=[@{@"kind":@"end", @"reason":reason,
                @"packet_encoding_failures":@(_packetEncodingFailures), @"send_failures":@(_sendFailures)} mutableCopy];
            if (_delayMs) end[@"delayed_totals"]=@{@"attempted":@(_delayedAttempts), @"sent":@(_delayedSent),
                @"encoding_failures":@(_delayedEncodeFailures), @"send_failures":@(_delayedSendFailures),
                @"expired_or_finished":@(_delayedAttempts-_delayedSent-_delayedEncodeFailures-_delayedSendFailures)};
            [self emit:end];
            close(_socket);
            _socket=-1;
        }
    }
}

- (void)inspect:(CMSampleBufferRef)sample sequence:(NSUInteger)sequence {
    if (![_config[@"inspect_attachments"] boolValue] || sequence%30!=1) return;
    for (NSDictionary *row in XR2TimingAttachments(sample)) {
        NSData *packet=XR2PacketData(row,_config[@"key"],_stream,sequence);
        if (packet.length && packet.length<1472)
            send(_socket,packet.bytes,packet.length,MSG_DONTWAIT);
    }
}

- (void)broadcastStartedWithSetupInfo:(NSDictionary *)setupInfo {
    _socket=-1;
    NSURL *url=[NSBundle.mainBundle URLForResource:@"WitnessConfig" withExtension:@"plist"];
    _config=[NSDictionary dictionaryWithContentsOfURL:url];
    _stream=NSUUID.UUID.UUIDString;
    struct sockaddr_in peer={.sin_len=sizeof(peer),.sin_family=AF_INET,.sin_port=htons([_config[@"port"] intValue])};
    if ([_config[@"key"] length]==32 && inet_pton(AF_INET, [_config[@"receiver"] UTF8String], &peer.sin_addr)==1)
        _socket=socket(AF_INET,SOCK_DGRAM,0);
    if (_socket<0 || connect(_socket,(struct sockaddr *)&peer,sizeof(peer))!=0) {
        [self finishBroadcastWithError:[NSError errorWithDomain:@"XR2 ReplayKit" code:1
                              userInfo:@{NSLocalizedDescriptionKey:@"The local rig receiver is unavailable."}]];
        return;
    }
    _started=NSProcessInfo.processInfo.systemUptime;
    NSMutableDictionary *start=[@{@"kind":@"start", @"schema":@"xr2-replaykit-pts-v1", @"uptime":@(_started),
                                   @"buffer_metadata":@"surface-clock-v1"} mutableCopy];
    NSInteger delay=[_config[@"delayed_read_ms"] integerValue];
    if ([_config[@"inspect_attachments"] boolValue]) start[@"timing_attachments"]=@1;
    if (delay>=1 && delay<=10) {
        _delayMs=delay;
        start[@"delayed_read_schema"]=@"xr2-paired-buffer-read-v1";
        start[@"delayed_read_ms"]=@(_delayMs);
    }
    [self emit:start];
    _limit=dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER,0,0,dispatch_get_global_queue(QOS_CLASS_DEFAULT,0));
    dispatch_source_set_timer(_limit,dispatch_time(DISPATCH_TIME_NOW,60*NSEC_PER_SEC),DISPATCH_TIME_FOREVER,0);
    __weak SampleHandler *weakSelf=self;
    dispatch_source_set_event_handler(_limit,^{
        SampleHandler *handler=weakSelf;
        [handler finish:@"time limit"];
        [handler finishBroadcastWithError:[NSError errorWithDomain:@"XR2 ReplayKit" code:2
                    userInfo:@{NSLocalizedDescriptionKey:@"The one-minute diagnostic has ended."}]];
    });
    dispatch_resume(_limit);
}

- (void)broadcastPaused { @synchronized(self) { if (!_finished) [self emit:@{@"kind":@"pause"}]; } }
- (void)broadcastResumed { @synchronized(self) { if (!_finished) [self emit:@{@"kind":@"resume"}]; } }
- (void)broadcastFinished { [self finish:@"operator"]; }

- (void)processSampleBuffer:(CMSampleBufferRef)sample withType:(RPSampleBufferType)type {
    if (type!=RPSampleBufferTypeVideo) return;
    double received=NSProcessInfo.processInfo.systemUptime;
    double earlyBegin, earlyEnd;
    NSUInteger sourceSeq;
    NSNumber *rotation=(__bridge NSNumber *)CMGetAttachment(sample,(__bridge CFStringRef)RPVideoSampleOrientationKey,NULL);
    @synchronized(self) {
        if (_finished || received-_started>=60 || _socket<0) return;
        // iOS Local Network consent may delay the first packet. Reuse exactly the
        // same sequence-zero announcement so the receiver can recognize this run.
        if (received-_lastAnnouncement>=1 && _startPacket.length) {
            if (send(_socket,_startPacket.bytes,_startPacket.length,MSG_DONTWAIT)<0) _sendFailures++;
            _lastAnnouncement=received;
        }
        if (!_delayMs) {
            sourceSeq=_seq;
            [self emit:XR2VideoSample(sample,rotation,received)];
            [self inspect:sample sequence:sourceSeq];
            return;
        }
        sourceSeq=_seq;
        earlyBegin=NSProcessInfo.processInfo.systemUptime;
        NSDictionary *early=XR2VideoSample(sample,rotation,received);
        earlyEnd=NSProcessInfo.processInfo.systemUptime;
        [self emit:early];
        _delayedAttempts++;
    }
    // The finish timer can run while this callback sleeps. The early datagram
    // has already left; the second observation never consumes a main sequence.
    NSDictionary *side=XR2DelayedRead(sample,rotation,received,earlyBegin,earlyEnd,_delayMs,_started+60.);
    @synchronized(self) {
        if (_finished || _socket<0 || NSProcessInfo.processInfo.systemUptime>=_started+60.) return;
        NSData *packet=XR2PacketData(side,_config[@"key"],_stream,sourceSeq);
        if (!packet.length || packet.length>=1472) _delayedEncodeFailures++;
        else if (send(_socket,packet.bytes,packet.length,MSG_DONTWAIT)<0) _delayedSendFailures++;
        else _delayedSent++;
        [self inspect:sample sequence:sourceSeq];
    }
}
@end

// SPDX-License-Identifier: Apache-2.0
// Adapted from LiveKit rtc-node 0.13.35 src/video_stream.ts. The pinned SDK's
// public wrapper drops FrameMetadata already supplied by its native binding.
// Keep this shim local, version-checked and covered by the real-room test.
import { createRequire } from 'node:module';
import { readFileSync } from 'node:fs';
import { VideoFrame, VideoSource } from '@livekit/rtc-node';
import { forwardedTiming } from './frame-timing.mjs';

const entry = import.meta.resolve('@livekit/rtc-node');
const pkg = JSON.parse(readFileSync(new URL('../package.json', entry), 'utf8'));
if (pkg.version !== '0.13.35')
  throw new Error('Review frame metadata shim before changing rtc-node');
const { FfiClient, FfiClientEvent, FfiHandle } = await import(
  new URL('./ffi_client.cjs', entry).href
);
const require = createRequire(entry);
const {
  NewVideoStreamRequest,
  VideoStreamType,
  CaptureVideoFrameRequest,
  FrameMetadataFeature,
} = require('@livekit/rtc-ffi-bindings');

export const timingFeatures = [
  FrameMetadataFeature.FMF_FRAME_ID,
  FrameMetadataFeature.FMF_USER_TIMESTAMP,
];

export class TaggedVideoSource extends VideoSource {
  captureTaggedFrame(value) {
    if (this.closed) throw new Error('VideoSource is closed');
    // Retain explicit sender metadata, but let this publisher assign its own
    // capture clock. A received timestampUs belongs to another clock domain.
    FfiClient.instance.request({
      message: {
        case: 'captureVideoFrame',
        value: new CaptureVideoFrameRequest({
          sourceHandle: this.ffiHandle.handle,
          buffer: value.frame.protoInfo(),
          timestampUs: 0n,
          rotation: value.rotation ?? 0,
          metadata: forwardedTiming(value),
        }),
      },
    });
  }
}

export class TaggedVideoStream extends ReadableStream {
  constructor(track) {
    let controller,
      disposed = false;
    const res = FfiClient.instance.request({
      message: {
        case: 'newVideoStream',
        value: new NewVideoStreamRequest({
          type: VideoStreamType.VIDEO_STREAM_NATIVE,
          trackHandle: track.ffi_handle.handle,
        }),
      },
    });
    const handle = new FfiHandle(res.stream.handle.id);
    const cleanup = () => {
      if (disposed) return;
      disposed = true;
      FfiClient.instance.off(FfiClientEvent.FfiEvent, receive);
      handle.dispose();
    };
    const receive = (event) => {
      if (
        disposed ||
        event.message.case !== 'videoStreamEvent' ||
        event.message.value.streamHandle !== handle.handle
      )
        return;
      const message = event.message.value.message;
      if (message.case === 'frameReceived') {
        const value = message.value;
        controller.enqueue({
          frame: VideoFrame.fromOwnedInfo(value.buffer),
          timestampUs: value.timestampUs,
          rotation: value.rotation,
          frameId: value.metadata?.frameId,
          userTimestamp: value.metadata?.userTimestamp,
        });
      } else if (message.case === 'eos') {
        cleanup();
        controller.close();
      }
    };
    super({
      start(value) {
        controller = value;
      },
      cancel: cleanup,
    });
    FfiClient.instance.on(FfiClientEvent.FfiEvent, receive);
  }
}

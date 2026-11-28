The Python modules in this directory are copied unchanged from
`PBL6_PersonStream075_BE_FE/src/event_ai/`, package version
`person075-be-fe-20261102-v1`. They provide the target-detail image and
instruction, geometric quality screen, ByteTrack adapter, appearance guard,
and shared actor/ROI types. The separately supplied detector weights and
Full075 checkpoint are not stored here. The AI Service integrates these
selected components with its existing FE–BE–AI WebSocket protocol; it does
not run the package's standalone PersonSession or HTTP server.

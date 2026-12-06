Inter is used by the FaceTime video compositor. Source: [Google Fonts' Inter distribution](https://github.com/google/fonts/tree/main/ofl/inter), retrieved December 2, 2026. The adjacent SIL Open Font License must accompany redistribution.

`InterMedium.ttf` is a static instance of the upstream Inter variable font, generated with fontTools `instantiateVariableFont` at `opsz=14`, `wght=500`. Instancing happens offline; fontTools is not a serving dependency. The same OFL applies. Its SHA-256 is `5ce4bf3bda0d5547a8b90147dca9a81b29ac45a04e5d7fd51c6749aa5095d97c`.

This is an iOS-inspired presentation, not Apple's font. SF Pro is not bundled. A font rendered into outgoing video is produced on the Linux server and cannot inherit the iPhone's native system font.

The web UI uses `-apple-system, BlinkMacSystemFont` and therefore uses the installed Apple system font on supported Apple browsers. The FaceTime compositor uses Inter Medium. Basic layout handles ordinary Latin captions efficiently; other scripts and combining marks retain Pillow's default shaping path.

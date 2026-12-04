# Release status and remaining requirements

| Area | Implemented | Not completed |
| --- | --- | --- |
| Web | Image inspection, installable interface and on-device binary research inference | End-to-end browser/device inference QA, clinical validation |
| Paper pipeline | Dataset preparation, three training stages, export, evaluation, API and UI integration | Training on a real lesion-annotated dataset, independent scientific validation |
| Binary TB-label baseline | Real public-data training, image-level evaluation and local research export | Verified patient-separated validation, clinical validation, physical-device verification |
| Android | Native project, local image flow, share sheet, CI debug APK workflow | Device testing, signed release AAB, Play Console submission |
| iOS | Native project, local image flow, share sheet, privacy manifest, simulator workflow | macOS/device verification, signing, TestFlight and App Store submission |
| Git | Source and workflows published on GitHub; web and research CI passed | Signed releases and store publishing |

Before store submission, configure developer accounts and signing, test image selection/export on devices, supply support contact and privacy URL, complete accurate privacy/health declarations and review claims against current store policies. This release cannot be advertised as diagnosing tuberculosis. A website preview, debug APK and simulator app are not store-approved releases.

The web frontend can point to an **authenticated research** service with `VITE_CXR_RESEARCH_API_URL` at build time. Use HTTPS except for loopback development; never place the API token in this variable. Set service CORS to explicit app origins (Android `https://localhost`, iOS `capacitor://localhost`, and the exact web origin as applicable), and verify actual origins on the devices. This integration is disabled unless explicitly configured.

No automatic website deployment, medical model training, or store publishing is triggered by the included workflows. Dataset downloads and licenses are not bundled.

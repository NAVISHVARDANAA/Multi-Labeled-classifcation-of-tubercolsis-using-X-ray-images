# Google Play release preparation

## Release artifact

- Application ID: `com.navishvardanaa.cxrresearchlab`
- Version name: `0.2.0`; version code: `2`; target Android API: 36.
- Android Actions workflow creates a debug APK for device checks and an unsigned release AAB for owner-controlled signing. The unsigned bundle cannot be uploaded as-is.
- The production listing must describe the actual educational/research intended use. Do not claim screening, diagnosis, disease exclusion or clinical accuracy. The trained classifier is an experimental dataset-label baseline, with no verified patient-separated clinical validation. Obtain a qualified clinical and regulatory assessment before offering patient-facing diagnostic functionality.

## Draft listing

**Name:** CXR Research Lab

**Short description:** Explore chest X-ray image processing and research model demonstrations.

**Full description:** An educational workspace for exploring chest radiograph image preprocessing, intensity histograms and experimental machine learning. The app includes a binary research classifier and exports image-processing research summaries. Processing takes place on the device, without a paid inference server. Use only appropriately authorized, de-identified research images. The experimental classifier cannot confirm or rule out tuberculosis or another condition. Consult a qualified healthcare professional for medical concerns and decisions. See the research method and privacy information within the app.

## Owner-controlled steps

1. Register or sign in at https://play.google.com/console/ using the publisher's own account. Standard registration is a one-time US$25 fee. Complete identity and device verification as required. No fee has been paid by this project.
2. Confirm rights for dataset-derived model weights and pretrained assets, and review intended use and applicable medical-device requirements with an appropriate professional. Health declarations must accurately describe the actual app; disclaimers alone do not establish compliance.
3. Download the unsigned AAB from the successful Android workflow. Use Android Studio's Generate Signed Bundle / APK wizard to create or select a publisher-controlled upload key and build a signed release bundle from the matching Git revision. Keep the private key and passwords outside Git; back them up securely. Enable Play App Signing and upload the signed AAB to internal testing.
4. Supply a public privacy-policy URL, support email, actual screenshots, app icon, feature graphic, content rating, Data safety and Health apps declaration. Verify that data safety answers match actual network and sharing behavior, including any configured optional research API. Review the policy on third-party libraries and the current Play Console requirements.
5. Test on physical devices: image selection, model initialization, research result, report export, cancellation/clear image, offline behavior, and privacy. Log failures and fix them before production. For newly created personal developer accounts, complete the applicable closed-test requirement (currently at least 12 testers continuously opted in for 14 days), then request production access.
6. Submit for review only after these checks and all applicable medical requirements are met. Actual publication remains dependent on Play approval and publisher access.

Official references: https://developer.android.com/studio/publish/app-signing ; https://support.google.com/googleplay/android-developer/answer/14151465 ; https://support.google.com/googleplay/android-developer/answer/14738291 ; https://developer.android.com/google/play/requirements/target-sdk

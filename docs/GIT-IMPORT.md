# Get the published project

The complete source is now published on GitHub. Clone it to get the current source and history:

```bash
git clone https://github.com/NAVISHVARDANAA/Multi-Labeled-classifcation-of-tubercolsis-using-X-ray-images.git cxr-research
cd cxr-research
```

No patient data, trained weights, secrets or signing keys are included. Follow the root README for installation and `TRAINING.md` for the separate dataset/model flow.

The CI workflow checks web and research software. Android testing APK and iOS simulator builds are manual workflows under Actions. They do not publish to stores and do not train models.

The earlier delivered ZIP also contains `cxr-complete.bundle`. This is an offline snapshot from before the GitHub upload; it has a different commit history. For offline inspection, run `git clone cxr-complete.bundle cxr-offline` outside an existing checkout. Use the GitHub clone for ongoing development. Do not force-push the older bundle over the published repository.

Authenticate with your own GitHub account or GitHub Desktop when pushing changes. Do not paste a token into a chat.

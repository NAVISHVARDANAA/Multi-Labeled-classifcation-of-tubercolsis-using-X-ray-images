# Import the complete project into your empty GitHub repository

The delivered ZIP contains source plus `cxr-complete.bundle`, a Git bundle with the `main` branch and commit history. No patient data, trained weights, secrets or signing keys are included.

After downloading and extracting it, run outside an existing Git checkout:

```bash
git clone cxr-complete.bundle cxr-research
cd cxr-research
git remote set-url origin https://github.com/NAVISHVARDANAA/Multi-Labeled-classifcation-of-tubercolsis-using-X-ray-images.git
git push -u origin main
```

Authenticate using your own GitHub account or GitHub Desktop. Do not paste a token into a chat. This push is for the currently empty repository; if it has acquired commits in the meantime, fetch and review them first. Never force-push to overwrite other work.

Once imported, the CI workflow runs web and research software checks. Android testing APK and iOS simulator builds are manual workflows under Actions. They do not publish to stores and do not train models. Follow `TRAINING.md` for the separate dataset/model flow.

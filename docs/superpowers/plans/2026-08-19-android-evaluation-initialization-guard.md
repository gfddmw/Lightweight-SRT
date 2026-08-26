# Android evaluation initialization guard

1. Add failing tests for a bounded instrumentation command and an explicit
   PyTorch Lite runtime compatibility contract.
2. Add phase-level translator initialization events, validate the bundled
   model manifest before native loading, and emit useful failure diagnostics.
3. Add a host-side instrumentation timeout that force-stops the app and
   preserves the stage/output needed to diagnose the timeout.
4. Re-export the `.ptl` using the Android Lite-compatible PyTorch 1.13.1
   toolchain, update the manifest, then build and run the focused tests.

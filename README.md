# Radar BlurPool

We're training an image classifier on simulated radar (SAR) pictures and testing it on real ones. Models trained this way do a lot worse on real pictures, and that drop is what we're studying. Our idea is that the model latches onto fine grain the simulator gets wrong. If that's true, blurring a little before each downsampling step should help. That's called anti-aliasing, and BlurPool is the layer that does it.

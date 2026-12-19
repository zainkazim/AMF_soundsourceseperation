# Adaptive matched filter for sound source separation: early exploration

This repository is the starting point of a media project at TU Ilmenau (2024) on sound source separation. The project planned to build an adaptive matched filter on top of FastMNMF (fast multichannel non-negative matrix factorization).

## What is here
- `adaptive_filter.py`: loads a recording, converts it to mono, computes its short-time Fourier transform (512-sample frames, half overlap) and plots the spectrogram in dB. It also defines the parameters planned for FastMNMF (2 components, 500 iterations, convergence threshold 1e-5). The separation itself is not implemented here.
- `07002136.wav`, `NHU05085149.wav`: the two test recordings.
- `roadmap.odt`: the planned steps of the project.
- `LinksHelp.odt`: background reading and links.

## Running it
Change `audio_path` in `adaptive_filter.py` to one of the WAV files, then:
```
pip install numpy scipy matplotlib soundfile
python adaptive_filter.py
```

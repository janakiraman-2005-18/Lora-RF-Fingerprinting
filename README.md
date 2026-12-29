# LoRa RF Fingerprinting

## Project Title
Embedded RF Fingerprinting for Anti-Counterfeit Authentication of LoRa IoT Devices

## Overview
This project implements RF fingerprinting-based device authentication using LoRa transmitters, RTL-SDR, digital signal processing and direct feature-range authentication.

## Repository Structure

| Folder | Description |
|---|---|
| 01_Final_Working_Project | Final successful implementation, datasets and trained model |
| 02_Research_Experiments | Research programs and experimental results |
| 03_Previous_Implementations | Previous algorithms, models and datasets |
| 04_Testing_and_Debugging | Testing, debugging and exploratory approaches |
| 05_Unclassified_Files | Files pending classification |
| 06_Hardware_and_Firmware | Hardware configuration and Arduino programs |
| 07_Research_Documents | Research paper and project documentation |

## Hardware and Software
- RTL-SDR
- SX1278 LoRa modules
- 433 MHz operating frequency
- Python
- Arduino
- Visual Studio Code

## Dataset Summary
- Enrollment sessions: 10
- Detected bursts: 153
- Extracted feature records: 146
- Quality-passed bursts: 138
- Training bursts: 83
- Calibration bursts: 27
- Held-out testing bursts: 28

## Final Authentication Method
- Amplitude Variation
- Phase Variation
- I/Q Gain Imbalance
- CFO-based quality filtering
- Authentication threshold: 60%
- Minimum usable bursts: 5

## Data Storage
Large raw I/Q recordings are maintained in a separate backup.

## Project Version
v1.0 — Academic research prototype.

## Purpose
Preserving the final implementation and complete research development history for future improvements and reproducibility.

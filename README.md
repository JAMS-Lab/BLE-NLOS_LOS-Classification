# BLE-NLOS_LOS-Classification

This repository provides an outdoor dataset and the **BCS-RGN** model code
for classifying line-of-sight (LOS) and non-line-of-sight (NLOS) conditions
from Bluetooth Low Energy (BLE) Channel Sounding measurements.

The dataset contains 12,000 frames of paired I/Q measurements collected with
two NXP KW45 boards at ten distances from 1 to 10 m. The paper reports
**99.12% mean test accuracy** when each distance was held out in turn.

**Paper**  
*LOS/NLOS Identification in Bluetooth Channel Sounding by a Riemannian Geometry Network*  
Yuan Ji, Aimin Jiang, Ning Xu, Min Li, and Hon Keung Kwan

The code includes signal preprocessing, the BCS-RGN architecture and the
[joint loss](BCS-RGN/README.md#joint-loss).

[Model code](BCS-RGN/) · [Quick start](BCS-RGN/README.md#quick-start)

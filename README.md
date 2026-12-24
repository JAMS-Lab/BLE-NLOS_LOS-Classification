# BLE-NLOS_LOS-Classification
NLOS/LOS classification using BLE CS

This repository provides an outdoor dataset and the **BCS-RGN** implementation
for classifying line-of-sight (LOS) and non-line-of-sight (NLOS) conditions
from Bluetooth Low Energy (BLE) Channel Sounding measurements.

The dataset contains 12,000 frames of paired I/Q measurements collected with
two NXP KW45 boards at ten distances from 1 to 10 m. BCS-RGN achieved
**99.12% mean test accuracy** when each distance was held out in turn.

**Paper**  
*LOS/NLOS Identification in Bluetooth Channel Sounding by a Riemannian Geometry Network*  
Yuan Ji, Aimin Jiang, Ning Xu, Min Li, and Hon Keung Kwan

[Source code](BCS-RGN/) · [Data preparation, setup, and experiments](BCS-RGN/README.md)

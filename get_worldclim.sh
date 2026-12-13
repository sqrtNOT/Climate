#!/bin/sh
# WorldClim 2.1, 10 arc-minute: bioclim variables (bio_1 = annual mean temperature) and elevation
set -e
mkdir -p data
cd data
for f in bio elev; do
	curl -sSfLO "https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_10m_$f.zip"
	unzip -oq "wc2.1_10m_$f.zip"
done

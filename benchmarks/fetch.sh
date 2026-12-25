#!/bin/sh
# Public collections the measurements use (about 8 GB). Usage: benchmarks/fetch.sh FOLDER
set -e
mkdir -p "$1" && cd "$1"
for name in \
    neurolabusc/dcm_qa neurolabusc/dcm_qa_nih neurolabusc/dcm_qa_uih neurolabusc/dcm_qa_xa30 neurolabusc/dcm_qa_ct neurolabusc/dcm_qa_philips \
    neurolabusc/dcm_qa_philips_enh neurolabusc/dcm_qa_ge neurolabusc/dcm_qa_canon neurolabusc/dcm_qa_decubitus neurolabusc/dcm_qa_enh \
    neurolabusc/dcm_qa_asl neurolabusc/dcm_qa_me SlicerRt/SlicerRtData QIICR/dcmqi ImagingDataCommons/highdicom pydicom/pydicom-data \
    robyoung/dicom-test-files neurolabusc/niivue-images ieee8023/covid-chestxray-dataset sartajbhuvaji/brain-tumor-classification-dataset
do
    folder=$(basename "$name")
    [ -d "$folder" ] || git clone -q --depth 1 "https://github.com/$name" || echo "not available: $name"
done
[ -d MedNIST ] || { curl -sL https://github.com/Project-MONAI/MONAI-extra-test-data/releases/download/0.8.1/MedNIST.tar.gz | tar xz; }
mkdir -p yunet  # the independent face finder
[ -f yunet/face_detection_yunet_2023mar.onnx ] || curl -sL -o yunet/face_detection_yunet_2023mar.onnx \
    https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx

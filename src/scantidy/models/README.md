Models used by scantidy. They run on this computer; nothing is downloaded or sent.

| File | What it does | Origin and licence |
| --- | --- | --- |
| `text.onnx` | finds text in images | PP-OCRv4 detection model of PaddleOCR, as packaged by RapidOCR. Apache-2.0 |
| `faces.tflite` | finds faces in photos | BlazeFace full range of MediaPipe, as packaged by face-detection-tflite. Apache-2.0 |
| `head.npz` | average head and its face region | Template of pydeface (Poldrack lab), reduced to 2.5 mm and 2 mm. MIT. The face region was extended over eyes and brow, at a safe distance from the brain (measured with the ICBM 152 brain map) |

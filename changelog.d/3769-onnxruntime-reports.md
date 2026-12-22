- Privacy: LCM-X switches off the usage reports that ONNX Runtime 1.29.0 and newer, the library behind the default local
  embeddings, sends to Microsoft. They hold computer details and an install id; we found no message text in the ones we
  read. If another plugin loads that library first, the log says so. `ORT_DISABLE_TELEMETRY=0` keeps the reports (#3769).

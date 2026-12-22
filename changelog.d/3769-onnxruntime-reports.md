- Privacy: the default local embeddings no longer let ONNX Runtime 1.29.0 and newer send usage reports to Microsoft.
  The reports held computer details and an install id, never message text. A value you set for
  `ORT_DISABLE_TELEMETRY` is kept (#3769).

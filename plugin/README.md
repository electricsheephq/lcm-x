# LCM-X for Hermes

LCM-X keeps the live context bounded, preserves raw conversation history, and
provides cited retrieval across sessions. This is the runtime catalog payload.

```sh
hermes plugins install hermes-lcm-x
hermes plugins enable hermes-lcm-x
```

Set `context.engine: lcm-x` in your Hermes configuration, then restart Hermes.

Local semantic recall needs the companion below; without it, recall uses full text.

```sh
hermes plugins install electricsheephq/lcm-x/companions/hermes-lcm-x-local-embeddings --ref 1d71fde3ab7b0669cca35adb531f8ffbcf0c760d
```

- [Setup and configuration](https://github.com/electricsheephq/lcm-x/blob/1d71fde3ab7b0669cca35adb531f8ffbcf0c760d/README.md)
- [Embedding setup](https://github.com/electricsheephq/lcm-x/blob/1d71fde3ab7b0669cca35adb531f8ffbcf0c760d/docs/embeddings-setup.md)
- [Catalog payload and provenance](https://github.com/electricsheephq/lcm-x/blob/1d71fde3ab7b0669cca35adb531f8ffbcf0c760d/docs/operations/catalog-payload.md)
- [License](https://github.com/electricsheephq/lcm-x/blob/1d71fde3ab7b0669cca35adb531f8ffbcf0c760d/LICENSE)

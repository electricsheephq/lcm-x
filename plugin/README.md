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
hermes plugins install electricsheephq/lcm-x/companions/hermes-lcm-x-local-embeddings --ref eb5b96f4c33f203fd2e2663add8f706bfe5985fa
```

- [Setup and configuration](https://github.com/electricsheephq/lcm-x/blob/eb5b96f4c33f203fd2e2663add8f706bfe5985fa/README.md)
- [Embedding setup](https://github.com/electricsheephq/lcm-x/blob/eb5b96f4c33f203fd2e2663add8f706bfe5985fa/docs/embeddings-setup.md)
- [Catalog payload and provenance](https://github.com/electricsheephq/lcm-x/blob/eb5b96f4c33f203fd2e2663add8f706bfe5985fa/docs/operations/catalog-payload.md)
- [License](https://github.com/electricsheephq/lcm-x/blob/eb5b96f4c33f203fd2e2663add8f706bfe5985fa/LICENSE)

# LCM-X for Hermes

LCM-X keeps the live context bounded, preserves raw conversation history, and
provides cited retrieval across sessions. This is the runtime catalog payload.

```sh
hermes plugins install hermes-lcm-x
hermes plugins enable hermes-lcm-x
```

Set `context.engine: lcm-x` in your Hermes configuration, then restart Hermes.

Search by meaning needs the package that this companion brings (about 40 to 55 MB, plus a 67 MB model). Without it,
recall searches by words. Restart Hermes afterwards.

```sh
hermes plugins install electricsheephq/lcm-x/companions/hermes-lcm-x-local-embeddings --ref 5f3848c49456db48bdbf11ed42cace5d9d9823cf --enable
```

- [Setup and configuration](https://github.com/electricsheephq/lcm-x/blob/d8027e79f743a2f53ea9f617f4a899b68ee867a9/README.md)
- [Embedding setup](https://github.com/electricsheephq/lcm-x/blob/d8027e79f743a2f53ea9f617f4a899b68ee867a9/docs/embeddings-setup.md)
- [Catalog payload and provenance](https://github.com/electricsheephq/lcm-x/blob/d8027e79f743a2f53ea9f617f4a899b68ee867a9/docs/operations/catalog-payload.md)
- [License](https://github.com/electricsheephq/lcm-x/blob/d8027e79f743a2f53ea9f617f4a899b68ee867a9/LICENSE)

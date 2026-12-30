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

- [Setup and configuration](https://github.com/electricsheephq/lcm-x/blob/54e43b8b1b9f5954de6bee78ed40714229873d5c/README.md)
- [Embedding setup](https://github.com/electricsheephq/lcm-x/blob/54e43b8b1b9f5954de6bee78ed40714229873d5c/docs/embeddings-setup.md)
- [Catalog payload and provenance](https://github.com/electricsheephq/lcm-x/blob/54e43b8b1b9f5954de6bee78ed40714229873d5c/docs/operations/catalog-payload.md)
- [License](https://github.com/electricsheephq/lcm-x/blob/54e43b8b1b9f5954de6bee78ed40714229873d5c/LICENSE)

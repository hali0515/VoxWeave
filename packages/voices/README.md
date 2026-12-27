# voxweave-voices

The part of [VoxWeave](https://github.com/hali0515/VoxWeave) that remembers who a voice belongs to: the voice library on disk, voiceprint matching, and speaker clustering. It needs Python 3.11 and numpy. It does not compute voiceprints and does not read audio: whoever uses it brings the vectors.

VoxWeave's own wheel already contains this package, so do not install both. Install it alone in a program that has its own embedding model.

| Module | What it does |
| --- | --- |
| `voicelibrary` | The library: load, match against, enroll, rename, forget |
| `voicelib_schema`, `voicelib_transitions` | Its documents and their validation; the changes as pure functions |
| `voicestore` | The older per-directory store (`voxweave.voices.json`), still read |
| `voicematch` | Scores, thresholds, and whether two sets of voiceprints may be compared at all |
| `voicespaces` | Names of the embedding models and the matching bars of each |
| `voicebase` | Vector, id and provenance checks shared by the above |
| `speakercluster` | Groups the turns of one recording by voice |
| `fsio` | Atomic and private (0600) file writes, bounded reads |

In a VoxWeave checkout the old paths (`voxweave.voicelibrary` and so on) are the same module objects.

The library directory is the caller's `cli_value`, else `VOXWEAVE_VOICES_DIR`, else what `voicelib_schema.configured_dir` returns, else `$XDG_DATA_HOME/voxweave/voices`. A program that must not touch the user's VoxWeave library always passes its own directory.

## Changing the file format

Two programs with different versions of this package may open the same library, so the older one has to refuse what it does not understand. Three rules keep that true:

1. A change of format raises `version` in both `identities.json` and the `spaces/*.json` files, in the same transition. `identities.json` is written first, because every operation reads it and `voxweave voices rename` reads nothing else. The file names stay the same: with a new name the older code sees no library and starts a second one.
2. Storing one more kind of personal data (a sound clip, a photo) is a change of format too, even if it goes into a new file and no existing field changes. Otherwise the older code's "forget" reports success and leaves that file behind.
3. New code still reads the old version. A library written in each past format stays in the tests.

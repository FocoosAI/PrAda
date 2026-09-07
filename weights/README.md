# Base weights

Download the official upstream FC-CLIP checkpoints and place them here:

- [ConvNeXt-L checkpoint](https://drive.google.com/file/d/1-91PIns86vyNaL3CzMmDD39zKGnPMtvj/view?usp=sharing) as `fcclip_cocopan.pth`
- [R50 checkpoint](https://drive.google.com/file/d/1tcB-8FNON-LwckXQbUyKcBA2G7TU65Zh/view?usp=sharing) as `fcclip_cocopan_r50.pth`

They are intentionally not redistributed with PrAda. You may instead pass a different directory with `--weights-root`.

The files used for the released prototypes and validation runs have these SHA-256 checksums:

```text
241c141e0fec7f3be7e06915daee60807502de3b7ae8b8cbef2560d6df346257  fcclip_cocopan.pth
0a8afb5424ea54b573c61a0bd26ce8f9e8fa60eb19f33f088da09daab82a5ee5  fcclip_cocopan_r50.pth
```

Verify them with `sha256sum weights/*.pth`. A different base checkpoint can change prototype matching and invalidates compact adapters, even when its filename is unchanged.

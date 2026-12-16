# Mesh integrity investigation

The locomotive already has open boundaries in the saved TRELLIS.2 Stage 4 mesh. Hard Surface then feeds this open, inconsistently wound surface into a signed-distance remesher. The pinned ComfyUI node requires consistent winding for that mode. A saved car processed with the default solid profile also has raw defects, yet its master has zero boundary edges. Asset and profile both differ between these runs, so they cannot establish how much damage the SDF stage alone contributed.

| Asset and stage | Faces | Boundary edges | Edges with more than two faces | Two-face edges with identical direction |
| --- | ---: | ---: | ---: | ---: |
| Locomotive, raw | 41,678,924 | 1,771,327 | 1,468,549 | 8,710,788 |
| Locomotive, master | 1,306,293 | 459,656 | 119,499 | 3,258 |
| Car, raw | 18,303,752 | 524,075 | 818,667 | 4,626,392 |
| Car, master | 999,646 | 0 | 1 | 0 |
| Waterworks, master | 998,500 | 0 | 36 | 0 |

An independent CPU count sorted the three directed edges of every triangle by unordered vertex pair. Master counts use exact position welding across UV and material seams and exclude triangles with repeated welded indices. Both raw checkpoints had valid indices and zero duplicate positions. The geode checkpoint was deleted. Waterworks had no local Stage 4 checkpoint.

## What the decoder emits

At ComfyUI commit `96489a738aa2b10cf8505d63348543d5d9e0595a`, `FlexiDualGridVaeDecoder` thresholds three learned intersection channels at zero. For each flagged axis, `flexible_dual_grid_to_mesh` needs all four neighboring sparse voxels to emit a quad. The corner order is fixed per axis, and a fourth learned weight chooses the diagonal. There is no global closure or face-orientation constraint in this step.

Every one of the locomotive's 20,839,462 emitted quads connected the four corners of a unit grid square in the saved voxel coordinates. For each of its 1,771,327 boundary edges, we checked the four possible incident grid squares against the full sparse coordinate set. On **1,121,058 edges (63.3%)**, only the emitted square had four available corners. For the car, 192,921 of 524,075 boundary edges (36.8%) had only one available square. The remaining 650,269 locomotive edges had additional complete squares that the decoder did not emit. The checkpoint preserves the resulting faces and coordinates. It omits the pre-threshold logits and rejected intersection flags, so it cannot distinguish training or sampling causes further upstream.

The locomotive used 58,636 tokens of a 98,304 budget, the car 27,902 of 65,536, and waterworks 44,547 of 49,152. All reached the requested 1536 grid. The locomotive and car latents both recorded coordinate resolution 96, which the decoder multiplies by 16.

## Local alternatives

- Switching every quad to its other diagonal in both raw meshes left all three edge metrics identical. Exact welding also left them identical.
- Reorienting two 100,000-triangle locomotive patches reduced inconsistent winding edges from 20,731 to 105 and from 19,543 to 86. Their boundary counts stayed at 4,436 and 8,947. Patch cropping adds its own boundaries, so only the paired differences are meaningful.
- The locomotive used an 896-grid SDF pass with QEF. Its 20,743,229 raw vertices exceed the workflow's 20-million precluster threshold. The pass also enables pole fixing, projection and small-component filtering. These operations follow raw extraction. The saved stages do not isolate their individual effects.

Neither tested change reconstructed missing surfaces. Determining which openings to preserve requires evidence beyond local edge incidence. All experiments used read-only source mounts. No repair was promoted or applied to a master.

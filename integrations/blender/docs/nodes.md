# Blender shader node coverage

The table summarizes factory socket probes in Blender 5.2.1 LTS and 5.3.0. Each column combines the default configuration and the enum and boolean combinations Blender accepted. An output can have different results across modes.

**Direct** means translation succeeded without a reported substitution. **Approximate** means the compiler reported a substitution. **Input fallback** means the output failed in isolation and a connected math or color input used its own default or another reported replacement. The export may also bake inputs. **Context** marks structural nodes, output nodes and sockets that need a graph interface.

These checks measure translation. Visual accuracy requires separate rendering tests. The probes have no images, mesh attributes, lighting or bake callbacks. Volume closures use the material Volume input. Shader to RGB receives a diffuse shader. For socket-level explanations, run `node_inventory.py` in Blender and pass its JSON to `node_summary.py`. Regenerate this page with `python3 node_summary.py --coverage 52.json 53.json` in the development checkout’s Blender test directory.

| Node | 5.2.1 LTS | 5.3.0 |
| --- | --- | --- |
| `NodeFrame` | Context | Context |
| `NodeGroupInput` | Context | Context |
| `NodeGroupOutput` | Context | Context |
| `NodeReroute` | Input fallback | Input fallback |
| `ShaderNodeAddShader` | Approximate | Approximate |
| `ShaderNodeAmbientOcclusion` | Approximate | Approximate |
| `ShaderNodeAttribute` | Input fallback | Input fallback |
| `ShaderNodeBackground` | Approximate | Approximate |
| `ShaderNodeBevel` | Input fallback | Input fallback |
| `ShaderNodeBlackbody` | Direct | Direct |
| `ShaderNodeBrightContrast` | Direct | Direct |
| `ShaderNodeBsdfAnisotropic` | Approximate | Approximate |
| `ShaderNodeBsdfDiffuse` | Direct | Direct |
| `ShaderNodeBsdfGlass` | Approximate, Direct | Approximate, Direct |
| `ShaderNodeBsdfHair` | Approximate | Approximate |
| `ShaderNodeBsdfHairPrincipled` | Approximate | Approximate |
| `ShaderNodeBsdfMetallic` | Approximate | Approximate |
| `ShaderNodeBsdfPrincipled` | Direct | Direct |
| `ShaderNodeBsdfRayPortal` | Approximate | Approximate |
| `ShaderNodeBsdfRefraction` | Approximate | Approximate |
| `ShaderNodeBsdfSheen` | Approximate | Approximate |
| `ShaderNodeBsdfToon` | Approximate | Approximate |
| `ShaderNodeBsdfTranslucent` | Direct | Direct |
| `ShaderNodeBsdfTransparent` | Direct | Direct |
| `ShaderNodeBump` | Direct | Direct |
| `ShaderNodeCameraData` | Input fallback | Input fallback |
| `ShaderNodeClamp` | Direct | Direct |
| `ShaderNodeCombineColor` | Direct | Direct |
| `ShaderNodeCombineXYZ` | Direct | Direct |
| `ShaderNodeDisplacement` | Input fallback | Input fallback |
| `ShaderNodeEeveeSpecular` | Approximate | Approximate |
| `ShaderNodeEmission` | Direct | Direct |
| `ShaderNodeFloatCurve` | Direct | Direct |
| `ShaderNodeFresnel` | Direct | Direct |
| `ShaderNodeGamma` | Direct | Direct |
| `ShaderNodeGroup` | Context | Context |
| `ShaderNodeHairInfo` | Direct, Input fallback | Direct, Input fallback |
| `ShaderNodeHoldout` | Approximate | Approximate |
| `ShaderNodeHueSaturation` | Direct | Direct |
| `ShaderNodeInvert` | Direct | Direct |
| `ShaderNodeLayerWeight` | Direct | Direct |
| `ShaderNodeLightAccumulation` | Unavailable | Approximate |
| `ShaderNodeLightEvaluation` | Unavailable | Input fallback |
| `ShaderNodeLightFalloff` | Input fallback | Input fallback |
| `ShaderNodeLightInfo` | Unavailable | Input fallback |
| `ShaderNodeLightIterInternalInput` | Unavailable | Input fallback |
| `ShaderNodeLightIterInternalOutput` | Unavailable | Context |
| `ShaderNodeLightPath` | Approximate, Direct, Input fallback | Approximate, Direct, Input fallback |
| `ShaderNodeMapRange` | Direct | Direct |
| `ShaderNodeMapping` | Direct | Direct |
| `ShaderNodeMath` | Direct | Direct |
| `ShaderNodeMix` | Direct | Direct |
| `ShaderNodeMixRGB` | Direct | Direct |
| `ShaderNodeMixShader` | Approximate | Approximate |
| `ShaderNodeNewGeometry` | Direct, Input fallback | Direct, Input fallback |
| `ShaderNodeNormal` | Direct | Direct |
| `ShaderNodeNormalMap` | Approximate, Direct, Input fallback | Approximate, Direct, Input fallback |
| `ShaderNodeObjectInfo` | Approximate, Direct, Input fallback | Approximate, Direct, Input fallback |
| `ShaderNodeOutputAOV` | Context | Context |
| `ShaderNodeOutputLight` | Context | Context |
| `ShaderNodeOutputLineStyle` | Context | Context |
| `ShaderNodeOutputMaterial` | Context | Context |
| `ShaderNodeOutputWorld` | Context | Context |
| `ShaderNodeParticleInfo` | Input fallback | Input fallback |
| `ShaderNodePointInfo` | Input fallback | Input fallback |
| `ShaderNodeRGB` | Direct | Direct |
| `ShaderNodeRGBCurve` | Direct | Direct |
| `ShaderNodeRGBToBW` | Direct | Direct |
| `ShaderNodeRadialTiling` | Input fallback | Input fallback |
| `ShaderNodeRaycast` | Context, Input fallback | Context, Input fallback |
| `ShaderNodeScript` | Context | Context |
| `ShaderNodeSeparateColor` | Direct | Direct |
| `ShaderNodeSeparateXYZ` | Direct | Direct |
| `ShaderNodeShaderToRGB` | Approximate | Approximate |
| `ShaderNodeShadowRaycast` | Unavailable | Input fallback |
| `ShaderNodeSqueeze` | Input fallback | Input fallback |
| `ShaderNodeSubsurfaceScattering` | Approximate | Approximate |
| `ShaderNodeTangent` | Input fallback | Input fallback |
| `ShaderNodeTexBrick` | Approximate | Approximate |
| `ShaderNodeTexChecker` | Approximate | Approximate |
| `ShaderNodeTexCoord` | Approximate, Direct, Input fallback | Approximate, Direct, Input fallback |
| `ShaderNodeTexEnvironment` | Input fallback | Input fallback |
| `ShaderNodeTexGabor` | Approximate | Approximate |
| `ShaderNodeTexGradient` | Approximate | Approximate |
| `ShaderNodeTexIES` | Input fallback | Input fallback |
| `ShaderNodeTexImage` | Input fallback | Input fallback |
| `ShaderNodeTexMagic` | Approximate | Approximate |
| `ShaderNodeTexNoise` | Approximate, Direct | Approximate, Direct |
| `ShaderNodeTexSky` | Input fallback | Input fallback |
| `ShaderNodeTexVoronoi` | Approximate | Approximate |
| `ShaderNodeTexWave` | Approximate | Approximate |
| `ShaderNodeTexWhiteNoise` | Direct | Direct |
| `ShaderNodeUVAlongStroke` | Input fallback | Input fallback |
| `ShaderNodeUVMap` | Approximate, Input fallback | Approximate, Input fallback |
| `ShaderNodeValToRGB` | Direct | Direct |
| `ShaderNodeValue` | Direct | Direct |
| `ShaderNodeVectorCurve` | Input fallback | Input fallback |
| `ShaderNodeVectorDisplacement` | Input fallback | Input fallback |
| `ShaderNodeVectorMath` | Direct | Direct |
| `ShaderNodeVectorRotate` | Direct | Direct |
| `ShaderNodeVectorTransform` | Direct | Direct, Input fallback |
| `ShaderNodeVertexColor` | Input fallback | Input fallback |
| `ShaderNodeVolumeAbsorption` | Direct | Direct |
| `ShaderNodeVolumeCoefficients` | Approximate, Direct | Approximate, Direct |
| `ShaderNodeVolumeInfo` | Input fallback | Input fallback |
| `ShaderNodeVolumePrincipled` | Approximate | Approximate |
| `ShaderNodeVolumeScatter` | Approximate, Direct | Approximate, Direct |
| `ShaderNodeWavelength` | Input fallback | Input fallback |
| `ShaderNodeWireframe` | Input fallback | Input fallback |

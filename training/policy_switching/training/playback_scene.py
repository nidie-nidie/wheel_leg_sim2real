from pathlib import Path

from PIL import Image, ImageDraw
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

from policy_switching.contracts import digest, write_json


def _physics_schemas(stage):
    return tuple((str(prim.GetPath()), tuple(schema for schema in prim.GetAppliedSchemas()
                  if "Physics" in schema or "Physx" in schema))
                 for prim in stage.Traverse()
                 if any("Physics" in schema or "Physx" in schema for schema in prim.GetAppliedSchemas()))


def _ground_properties(stage, path):
    root = stage.GetPrimAtPath(path)
    if not root.IsValid():
        raise ValueError(f"回放原地面不存在：{path}")
    return tuple((str(prim.GetPath()), str(prim.GetTypeName()),
                  tuple((attribute.GetName(), repr(attribute.Get())) for attribute in prim.GetAttributes()),
                  tuple((relation.GetName(), tuple(map(str, relation.GetTargets())))
                        for relation in prim.GetRelationships()))
                 for prim in Usd.PrimRange(root))


def _quad(stage, path, points, material):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateNormalsAttr([Gf.Vec3f(0., 0., 1.)] * 4)
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateDoubleSidedAttr(False)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return mesh


def _surface(stage, path, color):
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.)
    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material, shader


def install_reference_floor(environment, output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    direct, stage = environment.direct, environment.direct.sim.stage
    root_path = "/World/PlaybackReferences"
    if stage.GetPrimAtPath(root_path).IsValid():
        raise ValueError("回放视觉参照已存在")
    ground_path = direct.cfg.ground.prim_path
    ground_before = _ground_properties(stage, ground_path)
    schemas_before = _physics_schemas(stage)
    steps_before = direct.sim.current_time_step_index
    parameters_before = environment.audit()["parameters_sha256"]

    # 本地重复纹理的完整周期为1m，避免加载远程地面资产。
    texture = output / "reference_floor.png"
    image = Image.new("RGB", (512, 512), (191, 198, 202))
    draw = ImageDraw.Draw(image)
    for row in range(4):
        for column in range(4):
            if (row + column) % 2 == 0:
                draw.rectangle((column * 128, row * 128, (column + 1) * 128 - 1,
                                (row + 1) * 128 - 1), fill=(172, 179, 184))
    for coordinate in (128, 256, 384):
        draw.line((coordinate, 0, coordinate, 511), fill=(125, 138, 147), width=2)
        draw.line((0, coordinate, 511, coordinate), fill=(125, 138, 147), width=2)
    draw.line((0, 0, 0, 511), fill=(69, 89, 104), width=6)
    draw.line((0, 0, 511, 0), fill=(69, 89, 104), width=6)
    image.save(texture)

    UsdGeom.Xform.Define(stage, root_path)
    material, surface = _surface(stage, root_path + "/GridMaterial", (0.65, 0.65, 0.65))
    reader = UsdShade.Shader.Define(stage, root_path + "/GridMaterial/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    sampler = UsdShade.Shader.Define(stage, root_path + "/GridMaterial/Texture")
    sampler.CreateIdAttr("UsdUVTexture")
    sampler.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(texture)))
    sampler.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    sampler.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
    sampler.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
    sampler.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    sampler.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    surface.GetInput("diffuseColor").ConnectToSource(sampler.ConnectableAPI(), "rgb")

    top = float(direct.cfg.ground.translation[2] + direct.cfg.ground.spawn.size[2] / 2.)
    z, half_size = top + .001, 100.
    grid = _quad(stage, root_path + "/Grid", [(-half_size, -half_size, z), (half_size, -half_size, z),
                 (half_size, half_size, z), (-half_size, half_size, z)], material)
    UsdGeom.PrimvarsAPI(grid).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
        UsdGeom.Tokens.vertex).Set([(0., 0.), (200., 0.), (200., 200.), (0., 200.)])
    for axis, color in (("X", (.65, .07, .05)), ("Y", (.05, .43, .12))):
        axis_material, _ = _surface(stage, root_path + f"/{axis}Material", color)
        points = [(-100., -.009, z + .001), (100., -.009, z + .001),
                  (100., .009, z + .001), (-100., .009, z + .001)]
        if axis == "Y":
            points = [(-y, x, height) for x, y, height in points]
        _quad(stage, root_path + f"/{axis}Axis", points, axis_material)

    if _ground_properties(stage, ground_path) != ground_before or _physics_schemas(stage) != schemas_before:
        raise RuntimeError("地面视觉参照修改了原地面或物理API集合")
    if direct.sim.current_time_step_index != steps_before:
        raise RuntimeError("地面视觉参照创建时推进了物理步")
    parameters_after = environment.audit()["parameters_sha256"]
    if parameters_after != parameters_before:
        raise RuntimeError("地面视觉参照创建前后实际物理参数不同")
    report = {
        "style_reference": "a1_dreamwaq_amp_flat_grid_ground",
        "root_path": root_path, "ground_path": ground_path,
        "fine_grid_m": .25, "major_grid_m": 1., "size_m": [200., 200.],
        "visual_surface_height_m": z, "physical_ground_height_m": top,
        "axes": {"red": "world_X", "green": "world_Y"},
        "texture_path": str(texture), "texture_sha256": digest(texture),
        "physical_schemas_unchanged": True, "original_ground_properties_unchanged": True,
        "physics_steps_unchanged": True, "parameters_before_sha256": parameters_before,
        "parameters_after_sha256": parameters_after,
        "visual_meshes": [root_path + "/Grid", root_path + "/XAxis", root_path + "/YAxis"],
    }
    write_json(output / "reference_floor_report.json", report)
    return report

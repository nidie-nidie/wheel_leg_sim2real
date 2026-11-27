"""Generate four independent Keil targets from the sealed dev option template.

With no ST manifest this generates a reviewable project, never a ready firmware.
The build entry point requires an actual, hashed AC6 ST manifest first.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import xml.etree.ElementTree as ET

PROJECT = Path(__file__).resolve().parents[1]
MDK = PROJECT / "firmware" / "MDK-ARM"
VARIANTS = ("fudan_auto", "fudan_manual", "scut_auto", "scut_manual")
EXPECTED_ABI = dict(compiler="armclang", cpu="cortex-m7", fpu="fpv5-sp-d16", float_abi="hard")
DFP = PROJECT / "toolchain/packages/Keil.STM32H7xx_DFP.4.1.3"
FLASH_FILE = MDK / "Flash/STM32H72x-73x_1024.FLM"
FLASH_ARGS = r"-FD20000000 -FC8000 -FN1 -FF0STM32H72x-73x_1024.FLM -FS08000000 -FL0100000 -FP0(Flash\STM32H72x-73x_1024.FLM)"

def rel(path: Path) -> str:
    return os.path.relpath(path, MDK).replace("/", "\\")

def ai_path(value: str) -> Path:
    return (PROJECT.parent / value).resolve()

def inside_project(value: str) -> Path:
    path = ai_path(value)
    if not path.is_relative_to(PROJECT):
        raise ValueError(f"AI path outside deployment project: {value}")
    if not path.is_file():
        raise ValueError(f"Missing AI file: {path}")
    return path

def sealed_record(record: dict) -> Path:
    path = inside_project(record["path"])
    if path.stat().st_size != record["bytes"] or hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError(f"Sealed AI input changed: {path}")
    return path

def sealed_json(record: dict) -> dict:
    return json.loads(sealed_record(record).read_text(encoding="utf-8-sig"))

def same_record(left: dict, right: dict) -> bool:
    return (ai_path(left["path"]), left["bytes"], left["sha256"]) == (ai_path(right["path"]), right["bytes"], right["sha256"])

def read_ai(path: Path | None) -> dict | None:
    if path is None:
        return None
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if data.get("schema") != "H723KeilAiManifestV1":
        raise ValueError("Unsupported Keil AI manifest schema")
    if data.get("path_base") != "workspace":
        raise ValueError("AI manifest must declare workspace-relative paths")
    bundle = sealed_json(data["bundle"])
    if bundle.get("schema") != "H723ModelBundleExportV1":
        raise ValueError("Wrong source model bundle schema")
    for family in ("fudan", "scut"):
        item = data["families"][family]
        family_bundle = sealed_json(bundle["families"][family])
        if family_bundle.get("schema") != "H723FamilyModelBundleV1" or family_bundle.get("family") != family:
            raise ValueError(f"Wrong source family bundle: {family}")
        contract_path = sealed_record(bundle["contracts"][family])
        if item["abi"] != EXPECTED_ABI:
            raise ValueError(f"Unverified AI ABI for {family}: {item['abi']}")
        if not item["sources"] or not item["libraries"] or not item["include_dirs"]:
            raise ValueError(f"Incomplete real ST artifacts for {family}")
        for name in item["sources"] + item["libraries"]:
            if name not in item["sha256"]:
                raise ValueError(f"Unsealed ST source/library: {name}")
        for name, expected in item["sha256"].items():
            source = inside_project(name)
            actual = hashlib.sha256(source.read_bytes()).hexdigest()
            if expected != actual:
                raise ValueError(f"ST file identity mismatch: {name}")
        sealed_paths = {ai_path(name): digest for name, digest in item["sha256"].items()}
        if sealed_paths.get(contract_path) != bundle["contracts"][family]["sha256"]:
            raise ValueError(f"ST manifest does not seal the selected model contract: {family}")
        expected_sources = set()
        for task in ("walking", "recovery"):
            selected = item["models"][task]
            original = family_bundle["models"][task]
            network = f"{family}_{task}"
            if selected["network_name"] != network or selected["checkpoint_sha256"] != original["checkpoint"]["sha256"]:
                raise ValueError(f"Wrong family/task ST network for {family}/{task}")
            build = sealed_json(selected["build"])
            if (build.get("schema") != "H723STModelBuildV1" or build.get("network_name") != network or
                build.get("st_host_numeric_verified") is not True or item.get("st_host_numeric_verified") is not True):
                raise ValueError(f"Missing genuine ST host verification: {family}/{task}")
            if not same_record(build["export"], original["export"]):
                raise ValueError(f"ST build belongs to a different model export: {family}/{task}")
            exported = sealed_json(build["export"])
            if (exported["checkpoint"]["sha256"] != selected["checkpoint_sha256"] or
                exported["network_name"] != network or exported.get("onnx_verified") is not True or
                not same_record(exported["files"]["network.onnx"], original["network"])):
                raise ValueError(f"ST export/checkpoint/network identity mismatch: {family}/{task}")
            sealed_record(original["network"])
            sealed_record(build["validation_file"])
            if build["activation_bytes"] != item["activation_bytes"][task]:
                raise ValueError(f"ST activation requirement mismatch: {family}/{task}")
            for record in build["sources"] + build["headers"]:
                actual_path = sealed_record(record)
                if sealed_paths.get(actual_path) != record["sha256"]:
                    raise ValueError(f"ST build output omitted/replaced in manifest: {actual_path}")
            expected_sources.update(sealed_record(record) for record in build["sources"])
            for command in build["commands"].values():
                if command["returncode"] != 0:
                    raise ValueError(f"Failed ST command in build record: {family}/{task}")
                sealed_record(command["stdout"])
                sealed_record(command["stderr"])
        if expected_sources != {ai_path(name) for name in item["sources"]}:
            raise ValueError(f"Selected ST sources differ from verified generated outputs: {family}")
        if item["shared_activation_bytes"] != max(item["activation_bytes"].values()):
            raise ValueError(f"ST activation summary mismatch: {family}")
        for name in item["include_dirs"]:
            folder = ai_path(name)
            if not folder.is_relative_to(PROJECT) or not folder.is_dir():
                raise ValueError(f"Missing ST include directory: {name}")
        selected_contracts = {ai_path(name) / "h723_model_contract.h" for name in item["include_dirs"]
                              if (ai_path(name) / "h723_model_contract.h").is_file()}
        if selected_contracts != {contract_path}:
            raise ValueError(f"Ambiguous or stale family model contract include: {family}")
    return data

def group(target: ET.Element, title: str, files: list[Path], enabled: bool = True) -> None:
    parent = target.find("Groups")
    assert parent is not None
    g = ET.SubElement(parent, "Group")
    ET.SubElement(g, "GroupName").text = title
    options = ET.SubElement(g, "GroupOption")
    common = copy.deepcopy(target.find("TargetOption/CommonProperty"))
    assert common is not None
    common.find("IncludeInBuild").text = "1" if enabled else "0"
    options.append(common)
    arm = ET.SubElement(options, "GroupArmAds")
    for name in ("Cads", "Aads"):
        arm.append(copy.deepcopy(target.find("TargetOption/TargetArmAds/" + name)))
    fs = ET.SubElement(g, "Files")
    for source in files:
        f = ET.SubElement(fs, "File")
        ET.SubElement(f, "FileName").text = source.name
        kind = "2" if source.suffix.lower() in (".s", ".asm") else "4" if source.suffix.lower() in (".lib", ".a") else "1"
        ET.SubElement(f, "FileType").text = kind
        ET.SubElement(f, "FilePath").text = rel(source)

def text_at(root: ET.Element, xpath: str, value: str) -> None:
    node = root.find(xpath)
    if node is None:
        raise ValueError(f"Sealed reference is missing option {xpath}")
    node.text = value

def flash_configuration() -> dict:
    pdsc_path = DFP / "Keil.STM32H7xx_DFP.pdsc"
    pdsc = ET.parse(pdsc_path).getroot()
    device = pdsc.find(".//device[@Dname='STM32H723VGTx']")
    if device is None:
        raise ValueError("Official DFP does not describe STM32H723VGTx")
    parents = {child: parent for parent in pdsc.iter() for child in parent}
    node = device
    algorithm = None
    while node is not None and algorithm is None:
        algorithm = node.find("algorithm[@default='1']")
        node = parents.get(node)
    expected = dict(name="CMSIS/Flash/STM32H72x-73x_1024.FLM",start="0x08000000",size="0x00100000",RAMstart="0x20000000",RAMsize="0x8000",default="1")
    if algorithm is None or algorithm.attrib != expected:
        raise ValueError("Official H723 flash algorithm/memory contract differs")
    source = DFP / algorithm.get("name")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if not FLASH_FILE.is_file() or hashlib.sha256(FLASH_FILE.read_bytes()).hexdigest() != digest:
        raise ValueError("Project-local H723 flash algorithm is missing or changed")
    return {"device":"STM32H723VGTx","pack":"Keil.STM32H7xx_DFP.4.1.3","algorithm":rel(FLASH_FILE),
        "sha256":digest,"pdsc_sha256":hashlib.sha256(pdsc_path.read_bytes()).hexdigest(),
        "contract":expected,"hardware_programming_tested":False,"workspace_package_verified":True}

def generate_debug_options() -> None:
    template = ET.parse(MDK / "reference_dev.uvoptx")
    root = template.getroot()
    base = copy.deepcopy(root.find("Target"))
    for node in list(root):
        if node.tag in ("Target","Group"):
            root.remove(node)
    for index, variant in enumerate(VARIANTS):
        target = copy.deepcopy(base)
        root.append(target)
        text_at(target,"TargetName",variant)
        text_at(target,"TargetOption/CLKADS","400000000")
        for option in ("OPTTT/RunTarget","OPTTT/RunSim","DebugOpt/tLdApp","DebugOpt/tGomain","DebugOpt/sLdApp","DebugOpt/sGomain"):
            text_at(target,"TargetOption/"+option,"0")
        text_at(target,"TargetOption/OPTFL/IsCurrentTarget","1" if index==0 else "0")
        registry = target.find("TargetOption/TargetDriverDllRegistry")
        assert registry is not None
        for entry in registry.findall("SetRegEntry"):
            if entry.findtext("Key") in ("JL2CM3","CMSIS_AGDI","UL2CM3","ST-LINKIII-KEIL_SWO"):
                name = entry.find("Name")
                assert name is not None
                name.text, count = re.subn(r"-FD[0-9A-Fa-f]+ -FC[0-9A-Fa-f]+ -FN\d+ -FF0\S+ -FS[0-9A-Fa-f]+ -FL[0-9A-Fa-f]+ -FP0\([^)]*\)",lambda match:FLASH_ARGS,name.text or "")
                if count != 1:
                    raise ValueError("Reference debug profile has no unique H723 flash selection")
        for tag in ("Breakpoint","WatchWindow1","WatchWindow2","MemoryWindow1","MemoryWindow2"):
            node=target.find("TargetOption/"+tag)
            if node is not None: node.clear()
    ET.indent(root,space="  ")
    template.write(MDK/"sim2real_h723.uvoptx",encoding="utf-8",xml_declaration=True)

def generate(ai: dict | None) -> dict:
    flash = flash_configuration()
    template = ET.parse(MDK / "reference_dev.uvprojx")
    root = template.getroot()
    targets = root.find("Targets")
    assert targets is not None
    # CMSIS 来自封存 BSP；本工程没有使用模板中旧目标的 RTE 组件。
    rte = root.find("RTE")
    if rte is not None:
        rte.clear()
        for tag in ("apis", "components", "files"):
            ET.SubElement(rte, tag)
    base = copy.deepcopy(targets.find("Target"))
    targets.clear()
    board = PROJECT / "firmware" / "board"
    freertos = board / "Middlewares" / "Third_Party" / "FreeRTOS" / "Source"
    includes = [PROJECT/"include", PROJECT/"firmware"/"App", board/"Core"/"Inc",
        board/"Drivers"/"STM32H7xx_HAL_Driver"/"Inc",
        board/"Drivers"/"STM32H7xx_HAL_Driver"/"Inc"/"Legacy",
        board/"Drivers"/"CMSIS"/"Device"/"ST"/"STM32H7xx"/"Include",
        board/"Drivers"/"CMSIS"/"Include", freertos/"include", freertos/"CMSIS_RTOS",
        freertos/"portable"/"RVDS"/"ARM_CM4F", board/"BSP"/"Inc",
        board/"Components"/"Device"/"Inc", board/"Components"/"Algorithm"/"Inc",
        board/"Components"/"Controller"/"Inc", board/"Components"/"Lib"/"Inc",
        board/"Application"/"Task"/"Inc", board/"Application"/"TypeDef"/"Inc",
        board/"Application"/"RobotParam"/"Inc", board/"SystemView"/"SEGGER",
        board/"SystemView"/"SEGGER"/"Syscalls", board/"SystemView"/"Config",
        board/"SystemView"/"Sample"/"FreeRTOSV10", board/"SystemView"/"Sample"/"FreeRTOSV10"/"Patch",
        board/"Middlewares"/"ST"/"ARM"/"DSP"/"Inc", board/"USB_DEVICE"/"App", board/"USB_DEVICE"/"Target",
        board/"Middlewares"/"ST"/"STM32_USB_Device_Library"/"Core"/"Inc",
        board/"Middlewares"/"ST"/"STM32_USB_Device_Library"/"Class"/"CDC"/"Inc"]
    common = {
        "Deployment/Core": sorted(p for p in (PROJECT/"src").glob("*.c")
            if p.name not in ("h723_can_owner.c", "h723_health.c")),
        "Deployment/App": sorted((PROJECT/"firmware"/"App").glob("*.c")),
        "Startup": [MDK/"startup_stm32h723xx.s"],
        "Board/Core": sorted((board/"Core"/"Src").glob("*.c")),
        "Board/HAL": sorted((board/"Drivers"/"STM32H7xx_HAL_Driver"/"Src").glob("*.c")),
        "Board/IMU": [board/"Components"/"Device"/"Src"/"BMI088driver.c",
            board/"Components"/"Device"/"Src"/"BMI088Middleware.c",
            board/"Components"/"Algorithm"/"Src"/"Mahony_Filter.c",
            board/"Application"/"Task"/"Src"/"INS_Task.c",
            board/"Components"/"Controller"/"Src"/"PID.c",
            board/"Components"/"Algorithm"/"Src"/"LPF.c",
            board/"Components"/"Lib"/"Src"/"User_Lib.c"],
        "Board/DevMotorCAN": [board/"Components"/"Device"/"Src"/"Motor.c",
            board/"BSP"/"Src"/"bsp_can.c"],
        "Board/DevPS2": [board/"Application"/"Task"/"Src"/"PS2_Task.c"],
        "Board/TimingPWM": [board/"BSP"/"Src"/"bsp_dwt.c", board/"BSP"/"Src"/"bsp_pwm.c", board/"BSP"/"Src"/"bsp_gpio.c"],
        "FreeRTOS": sorted(freertos.glob("*.c")) + [freertos/"CMSIS_RTOS"/"cmsis_os.c",
            freertos/"portable"/"MemMang"/"heap_4.c", freertos/"portable"/"RVDS"/"ARM_CM4F"/"port.c"],
        "USB": sorted((board/"USB_DEVICE"/"App").glob("*.c")) + sorted((board/"USB_DEVICE"/"Target").glob("*.c")) +
            sorted((board/"Middlewares"/"ST"/"STM32_USB_Device_Library"/"Core"/"Src").glob("*.c")) +
            [board/"Middlewares"/"ST"/"STM32_USB_Device_Library"/"Class"/"CDC"/"Src"/"usbd_cdc.c"],
    }
    missing = sorted({str(p.relative_to(PROJECT)) for files in common.values() for p in files if not p.is_file()})
    for variant in VARIANTS:
        family, mode = variant.split("_")
        assets = PROJECT/"firmware"/"generated-assets"/variant/"h723_assets.s"
        if not assets.is_file(): missing.append(str(assets.relative_to(PROJECT)))
        target = copy.deepcopy(base)
        targets.append(target)
        text_at(target,"TargetName",variant)
        text_at(target,"pArmCC","6240000::V6.24::ARMCLANG")
        text_at(target,"pCCUsed","6240000::V6.24::ARMCLANG")
        opts = target.find("TargetOption")
        assert opts is not None
        prefix="TargetCommonOption/"
        text_at(opts,prefix+"OutputDirectory",f"..\\..\\build\\keil\\{variant}\\")
        text_at(opts,prefix+"OutputName",variant)
        text_at(opts,prefix+"ListingPath",f"..\\..\\build\\keil\\{variant}\\")
        text_at(opts,prefix+"Cpu",'IRAM(0x20000000-0x2001FFFF) IRAM2(0x24000000-0x2401FFFF) IROM(0x8000000-0x80FFFFF) CLOCK(400000000) FPU3(DFPU) CPUTYPE("Cortex-M7") ELITTLE')
        text_at(opts,prefix+"SFDFile","")
        text_at(opts,prefix+"FlashDriverDll","UL2CM3(-S0 -C0 -P0 "+FLASH_ARGS+")")
        for phase in ("BeforeCompile","BeforeMake","AfterMake"):
            for number in (1,2):
                text_at(opts,prefix+f"{phase}/RunUserProg{number}","0")
                text_at(opts,prefix+f"{phase}/UserProg{number}Name","")
        # Loading a project must never trigger a flash update/download.
        text_at(opts,"Utilities/Flash1/UpdateFlashBeforeDebugging","0")
        controls="TargetArmAds/Cads/VariousControls/"
        text_at(opts,controls+"Define",f"USE_HAL_DRIVER,STM32H723xx,ARM_MATH_CM7,__FPU_PRESENT=1U,H723_BUILD_FAMILY={0 if family=='fudan' else 1},H723_BUILD_SWITCH_MODE={0 if mode=='auto' else 1}")
        text_at(opts,controls+"MiscControls","-std=c11 -mfpu=fpv5-sp-d16 -mfloat-abi=hard -ffp-mode=full -ffp-contract=off")
        text_at(opts,"TargetArmAds/ArmAdsMisc/RvdsVP","3")
        dirs=includes + ([PROJECT/"models"/"export_20261127_d"/family] if ai is None
            else [ai_path(p) for p in ai["families"][family]["include_dirs"]])
        text_at(opts,controls+"IncludePath",";".join(rel(p) for p in dirs))
        text_at(opts,"TargetArmAds/Aads/VariousControls/IncludePath",rel(board/"Core"/"Inc"))
        # Keep the sealed ARMASM syntax; suppress only AC6.24's tool deprecation notice.
        text_at(opts,"TargetArmAds/Aads/ClangAsOpt","4")
        text_at(opts,"TargetArmAds/Aads/VariousControls/MiscControls","--diag_suppress=A1950W")
        text_at(opts,"TargetArmAds/LDads/ScatterFile","sim2real_h723.sct")
        text_at(opts,"TargetArmAds/LDads/useFile","1")
        text_at(opts,"TargetArmAds/LDads/Misc","--map --info=sizes,totals,unused,veneers --callgraph")
        old=target.find("Groups")
        if old is not None: target.remove(old)
        ET.SubElement(target,"Groups")
        for title, files in common.items(): group(target,title,files)
        for asset_variant in VARIANTS:
            group(target,"Deployment/Identity/"+asset_variant,
                [PROJECT/"firmware"/"generated-assets"/asset_variant/"h723_assets.s"], asset_variant == variant)
        if ai is not None:
            for ai_family in ("fudan", "scut"):
                data=ai["families"][ai_family]
                group(target,"ST Generated AI/"+ai_family,[ai_path(p) for p in data["sources"]], ai_family == family)
            libraries = sorted({ai_path(p) for data in ai["families"].values() for p in data["libraries"]})
            group(target,"ST Runtime",libraries)
    ET.indent(root,space="  ")
    template.write(MDK/"sim2real_h723.uvprojx",encoding="utf-8",xml_declaration=True)
    generate_debug_options()
    report={"schema":"H723KeilProjectGenerationV1","variants":list(VARIANTS),"ai_ready":ai is not None,
        "missing_common_files":missing,"excluded_legacy_outputs":["Chassis*","bsp_mcu.c","Detect_Task.c","Remote_Task.c",
            "h723_can_owner.c","h723_health.c"],
        "control_runtime":"rm_test_dev_control_replacement",
        "reference_commit":"55a063a0cbca567c79ca5727e6186cf9ab62a035",
        "float_mode":"full","fp_contract":"off","fpu":"fpv5-sp-d16","float_abi":"hard","flash":flash}
    (MDK/"generation.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    return report

def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument("--ai-manifest",type=Path)
    args=parser.parse_args()
    print(json.dumps(generate(read_ai(args.ai_manifest)),indent=2))

if __name__ == "__main__": main()

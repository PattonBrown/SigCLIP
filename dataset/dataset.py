import json
import os
import random

import numpy as np
import tifffile as tiff
import torch
import torch.utils.data as data
from PIL import Image, UnidentifiedImageError


def generate_class_info(dataset_name):
    class_name_map_class_id = {}
    if dataset_name == 'mvtec':
        obj_list = ['carpet', 'bottle', 'hazelnut', 'leather', 'cable', 'capsule', 'grid', 'pill',
                    'transistor', 'metal_nut', 'screw', 'toothbrush', 'zipper', 'tile', 'wood']
    elif dataset_name == 'mvtec3d':
        obj_list = ['bagel', 'carrot',  'dowel',  'potato', 'rope', 'cable_gland',  'cookie',
                    'foam', 'peach', 'tire']
    elif dataset_name == 'visa':
        obj_list = ['candle', 'capsules', 'cashew', 'chewinggum', 'fryum', 'macaroni1', 'macaroni2',
                    'pcb1', 'pcb2', 'pcb3', 'pcb4', 'pipe_fryum']
    elif dataset_name == 'mpdd':
        obj_list = ['bracket_black', 'bracket_brown', 'bracket_white', 'connector', 'metal_plate', 'tubes']
    elif dataset_name == 'btad':
        obj_list = ['01', '02', '03']
    elif dataset_name == 'DAGM_KaggleUpload':
        obj_list = ['Class1', 'Class2', 'Class3', 'Class4', 'Class5', 'Class6', 'Class7', 'Class8', 'Class9', 'Class10']
    elif dataset_name == 'SDD':
        obj_list = ['electrical commutators']
    elif dataset_name == 'DTD':
        obj_list = ['Woven_001', 'Woven_127', 'Woven_104', 'Stratified_154', 'Blotchy_099', 'Woven_068', 'Woven_125', 'Marbled_078', 'Perforated_037', 'Mesh_114', 'Fibrous_183', 'Matted_069']
    elif dataset_name == 'colon':
        obj_list = ['colon']
    elif dataset_name == 'ISBI':
        obj_list = ['skin']
    elif dataset_name == 'Chest':
        obj_list = ['chest']
    elif dataset_name == 'thyroid':
        obj_list = ['thyroid']
    elif dataset_name == 'xmz_cropped' or dataset_name == 'xmz':
        obj_list = ['cls1', 'cls2']
    elif dataset_name == 'Kvasir':
        obj_list = ['colon']
    elif dataset_name == 'medical':
        obj_list = ['brain',  'liver',  'retinal']
    elif dataset_name == 'medical-cls':
        obj_list = ['Br35H', 'BrainMRI', 'HeadCT']
    elif dataset_name == 'medical-seg':
        obj_list = ['ClinicDB',  'ColonDB', 'Endo',  'ISIC', 'Kvasir']
    elif dataset_name == 'RealIAD':
        obj_list = ["audiojack", "bottle_cap", "button_battery", "end_cap", "eraser", "fire_hood", "mint", "mounts", "pcb", "phone_battery",
                    "plastic_nut", "plastic_plug", "porcelain_doll", "regulator", "rolled_strip_base", "sim_card_set", "switch", "tape", "terminalblock",
                    "toothbrush", "toy", "toy_brick", "transistor1", "u_block", "usb", "usb_adaptor", "vcpill", "wooden_beads", "woodstick", "zipper"]
    elif dataset_name == 'Real-IAD-Variety':
        obj_list = ["2pin_block_plug", "3_adapter", "3pin_aviation_connector", "4_wire_stepping_motor", "D-sub-connector", "DVD_switch", "LED_indicator",
                    "PLCC_socket", "VR_joystick", "access_card", "accurate_detection_switch", "aircraft_model_head", "angled_toggle_switch", "audio_jack_socket",
                    "bag_buckle", "ball_pin", "balun_transformer", "battery", "battery_holder_connector", "battery_socket_connector", "bend_connector", "blade_switch",
                    "blue_light_switch", "bluetooth_module", "boost_converter_module", "bread_model", "brooch_clasp_accessory", "button_battery_holder", "button_motor",
                    "button_switch", "car_door_lock_switch", "ceramic_fuse", "ceramic_wave_filter", "charging_port", "chip-inductor", "circuit_breaker",
                    "circular_aviation_connector", "common-mode-choke", "common-mode-filter", "connector", "connector_housing-female", "console_switch",
                    "crimp_st_cable_mount_box", "dc_jack", "dc_power_connector", "detection_switch", "duckbill_circuit_breaker", "earphone_audio_unit",
                    "effect_transistor", "electronic_watch_movement", "ethernet-connector", "ferrite_bead", "ffc_connector_plug", "flow_control_valve",
                    "flower_copper_shape", "flower_velvet_fabric", "fork-crimp-terminal", "fuse_cover", "fuse_holder", "gear", "gear_motor", "green-ring-filter",
                    "hairdryer_switch", "hall_effect_sensor", "headphone_jack-female", "headphone_jack_socket", "hex_plug", "humidity_sensor", "ingot_buckle",
                    "insect_metal_parts", "inverter_connector", "jam_jar_model", "joystick_switch", "kfc_push-key_switch", "knob-cap", "laser_diode", "lattice_block_plug",
                    "lego-pin-connector-plate", "lego-propeller", "lego-reel", "lego-technical-gear", "lego-turbine", "lighting_connector", "lilypad_led", "limit-switch",
                    "lithium_battery_plug", "littel-fuse", "little_cow_model", "lock", "long-zipper", "meteor_hammer_arrowhead", "miniature_laser_module",
                    "miniature_lifting_motor", "miniature_motor", "miniature_stepper_motor", "mobile_charging_connector", "model_steering_module", "monitor_socket",
                    "motor_bracket", "motor_gear_reducer", "motor_plug", "mouse_socket", "multi_function_switch", "nylon_ball_head", "optical_fiber_outlet",
                    "pencil_sharpener", "pinboard_connector", "pitch_connector", "pneumatic_elbow", "pot_core", "potentiometer", "power_bank_module",
                    "power_inductor", "power_jack", "power_strip_socket", "pulse_transformer", "purple-clay-pot", "push_button_switch", "push_in_terminal",
                    "recorder_switch", "rectangular-connector-accessories", "red_terminal", "retaining_ring", "rheostat", "rotary_position_sensor",
                    "round_twist_switch", "self-lock_switch", "shelf_support_module", "side_press_switch", "side_release_buckle", "silicon_cell_sensor", "sim_card_reader",
                    "single-pole_potentiometer", "single_switch", "slide_switch", "slipper- model", "small_leaf", "smd_receiver_module", "solderless_adapter",
                    "spherical_airstone", "spring_antenna", "square_terminal", "steering_T-head", "steering_wheel", "suction-cup", "telephone_spring_switch",
                    "tension_snap_release_clip", "thumbtack", "thyristor", "toy-tire", "traceless_hair_clip", "travel_switch", "travel_switch_green",
                    "tubular_key_switch", "vacuum_switch", "vehicle_harness_conductor", "vertical-adjustable-resistor", "vibration_motor",
                    "volume_potentiometer", "wireless_receiver_module"]
    else:
        obj_list = []

    for k, index in zip(obj_list, range(len(obj_list))):
        class_name_map_class_id[k] = index

    return obj_list, class_name_map_class_id


def _safe_open_image(path: str) -> Image.Image:
    try:
        img = Image.open(path)
    except UnidentifiedImageError:
        arr = tiff.imread(path)
        img = Image.fromarray(arr)
    return img


def _ensure_rgb(img: Image.Image) -> Image.Image:
    if img.mode == 'L':
        img = Image.merge("RGB", (img.copy(), img.copy(), img.copy()))
    return img


def _build_zero_mask_like(img: Image.Image) -> Image.Image:
    return Image.fromarray(np.zeros((img.size[1], img.size[0]), dtype=np.uint8), mode='L')


def _load_mask(root: str, mask_path: str, img_ref: Image.Image) -> Image.Image:
    # empty / missing -> all zeros
    if mask_path is None or mask_path == "":
        return _build_zero_mask_like(img_ref)

    full = os.path.join(root, mask_path)
    # some datasets may store "mask_path" as a dir; treat as empty
    if os.path.isdir(full):
        return _build_zero_mask_like(img_ref)

    m = np.array(Image.open(full).convert('L')) > 0
    return Image.fromarray(m.astype(np.uint8) * 255, mode='L')


class Dataset(data.Dataset):
    """
    Query dataset used by BOTH training and testing.

    Key improvements vs original:
    1) Explicit query_split / prompt_split, defaults keep old behavior.
    2) Proper k_shots prompts returned as [S,C,H,W] (prompt_mode='kshot').
    3) Deterministic prompt sampling via per-class RNG (seeded).
    4) Safe for other datasets: if split missing -> fallback logic.
    """
    def __init__(
        self,
        root,
        transform,
        target_transform,
        dataset_name,
        k_shots,
        save_dir,
        mode='train',
        seed=10,
        class_name=None,

        # ✅NEW: control where queries come from
        query_split="train",         # only used when mode='train'
        # ✅NEW: control where prompts come from
        prompt_split="train",
        # ✅NEW: return prompts as k-shot stack or single
        prompt_mode="kshot",         # 'kshot' -> [S,C,H,W], 'single' -> [1,C,H,W]
    ):
        self.root = root
        self.transform = transform
        self.target_transform = target_transform
        self.k_shots = int(k_shots)
        self.mode = mode
        self.save_dir = save_dir
        self.dataset_name = dataset_name
        self.seed = int(seed)

        self.query_split = query_split
        self.prompt_split = prompt_split
        self.prompt_mode = prompt_mode

        meta_info_json = json.load(open(f'{self.root}/meta.json', 'r'))

        # ----------- decide class list -----------
        # prefer "test" keys for class listing (as before); fallback to train if no test
        meta_test_info = meta_info_json.get('test', {}) or {}
        meta_train_info = meta_info_json.get('train', {}) or {}

        if class_name is not None:
            self.cls_names = [class_name]
        else:
            self.cls_names = list(meta_test_info.keys()) if len(meta_test_info) > 0 else list(meta_train_info.keys())

        # views
        if dataset_name == 'Real-IAD-Variety':
            self.view_list = ['C01', 'C02', 'C03', 'C04', "C05"]
        elif dataset_name == 'RealIAD':
            self.view_list = ['C1', 'C2', 'C3', 'C4', "C5"]
        else:
            self.view_list = ['0']

        self.obj_list = self.cls_names
        self.class_name_map_class_id = {k: i for i, k in enumerate(self.cls_names)}

        # ----------- build query list -----------
        if self.mode == 'train':
            # ✅ you can set query_split='test' to train on MVTec test (with anomalies)
            split_name = self.query_split
        else:
            split_name = 'test'

        split_dict = meta_info_json.get(split_name, None)
        if not split_dict:
            # robust fallback
            split_name = 'test' if meta_test_info else 'train'
            split_dict = meta_info_json.get(split_name, {})

        self.data_all = []
        for cls_name in self.cls_names:
            if cls_name not in split_dict:
                continue
            # Ensure each item has cls_name field filled correctly
            for it in split_dict[cls_name]:
                if 'cls_name' not in it:
                    it = dict(it)
                    it['cls_name'] = cls_name
                self.data_all.append(it)

        self.length = len(self.data_all)

        # ----------- prompt bank (per class) -----------
        # prompts are only used in training (train.py needs prompt_img)
        self.prompt_data_all = meta_info_json.get(self.prompt_split, {}) or {}
        self._prompt_bank = {}  # cls -> list of prompt items (len=k_shots)
        if self.mode == 'train' and self.k_shots > 0:
            # deterministic sampling per class
            for cls_name in self.cls_names:
                items = self.prompt_data_all.get(cls_name, [])
                # keep only normal if field exists
                normals = [x for x in items if int(x.get('anomaly', 0)) == 0]
                if len(normals) == 0:
                    # fallback: if no anomaly field or empty, use all
                    normals = items

                if len(normals) == 0:
                    raise RuntimeError(f"[Dataset] No prompt candidates for class={cls_name} in split={self.prompt_split}")

                rng = np.random.RandomState(self.seed + (hash(cls_name) % 100000))
                idx = rng.choice(len(normals), size=self.k_shots, replace=(len(normals) < self.k_shots))
                self._prompt_bank[cls_name] = [normals[i] for i in idx]

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        data = self.data_all[index]

        img_path = data['img_path']
        mask_path = data.get('mask_path', "")
        cls_name = data.get('cls_name', "")
        specie_name = data.get('specie_name', "")
        anomaly = int(data.get('anomaly', 0))
        view_id = data.get('view_id', '0')

        # sample_id logic
        if len(self.view_list) > 1:
            # robust
            parts = img_path.split('/')
            if len(parts) >= 3:
                sample_id = parts[-3] + parts[-2]
            else:
                sample_id = os.path.splitext(os.path.basename(img_path))[0]
        else:
            sample_id = os.path.splitext(os.path.basename(img_path))[0]

        # load query image
        img_full = os.path.join(self.root, img_path)
        img = _ensure_rgb(_safe_open_image(img_full))

        # load query mask
        if anomaly == 0:
            img_mask = _build_zero_mask_like(img)
        else:
            img_mask = _load_mask(self.root, mask_path, img)

        # -------- prompt images (k-shot) --------
        prompt_image_list = []
        if self.mode == 'train' and self.k_shots > 0:
            plist = self._prompt_bank.get(cls_name, None)
            if plist is None or len(plist) == 0:
                # extreme fallback: random from prompt split
                candidates = self.prompt_data_all.get(cls_name, [])
                candidates = [x for x in candidates if int(x.get('anomaly', 0)) == 0] or candidates
                rng = np.random.RandomState(self.seed + index)
                choose = rng.choice(len(candidates), size=self.k_shots, replace=(len(candidates) < self.k_shots))
                plist = [candidates[i] for i in choose]

            for p in plist:
                p_path = os.path.join(self.root, p['img_path'])
                p_img = _ensure_rgb(_safe_open_image(p_path))
                p_img = self.transform(p_img) if self.transform is not None else p_img
                prompt_image_list.append(p_img)

        # transforms for query
        img = self.transform(img) if self.transform is not None else img
        img_mask = self.target_transform(img_mask) if self.target_transform is not None and img_mask is not None else img_mask
        img_mask = [] if img_mask is None else img_mask

        # stack prompt -> Tensor
        if len(prompt_image_list) > 0:
            prompt_stack = torch.stack(prompt_image_list, dim=0)  # [S,C,H,W]
            if self.prompt_mode == "single":
                prompt_stack = prompt_stack[:1]  # [1,C,H,W]
        else:
            # keep shape consistent; train.py expects prompt_img exists in dict
            prompt_stack = torch.empty(0)

        return {
            'img': img,
            'img_mask': img_mask,
            'cls_name': cls_name,
            'anomaly': anomaly,
            'view_id': view_id,
            'sample_id': sample_id,
            'prompt_img': prompt_stack,
            'img_path': os.path.join(self.root, img_path),
            "cls_id": self.class_name_map_class_id.get(cls_name, 0),
        }


class PromptDataset(data.Dataset):
    """
    Used by test.py to build prompt memory.
    Kept mostly same, only small robustness: deterministic sampling + normal-only option could be added if needed.
    """
    def __init__(self, root, transform, target_transform, dataset_name, k_shots, save_dir, mode='test', seed=10, class_name=None):
        self.root = root
        self.transform = transform
        self.target_transform = target_transform
        self.k_shots = k_shots
        self.mode = mode
        self.save_dir = save_dir
        self.dataset_name = dataset_name

        if dataset_name == 'Real-IAD-Variety':
            self.view_list = ['C01', 'C02', 'C03', 'C04', "C05"]
        elif dataset_name == 'RealIAD':
            self.view_list = ['C1', 'C2', 'C3', 'C4', "C5"]
        else:
            self.view_list = ['0']

        self.prompt_data_all = []

        meta_info_json = json.load(open(f'{self.root}/meta.json', 'r'))
        meta_train_info = meta_info_json.get('train', {}) or meta_info_json.get('test', {}) or {}

        if class_name is not None:
            self.cls_names = [class_name]
        else:
            self.cls_names = list(meta_train_info.keys())
        self.obj_list = self.cls_names

        self.class_name_map_class_id = {k: i for i, k in enumerate(self.cls_names)}

        if self.k_shots > 0:
            fs_txt = f'{dataset_name}_{seed}seed_{str(self.k_shots)}shot_{mode}_prompts.txt'
            prompt_save_dir = os.path.join(save_dir, fs_txt)

            # make deterministic
            rng = np.random.RandomState(seed)

            if len(self.view_list) > 1:
                for cls_name in self.cls_names:
                    data_tmp = meta_train_info.get(cls_name, [])
                    for view_id in self.view_list:
                        data_view_tmp = [item for item in data_tmp if item.get('view_id', '') == view_id]
                        if len(data_view_tmp) == 0:
                            continue
                        indices = rng.choice(len(data_view_tmp), size=self.k_shots, replace=(len(data_view_tmp) < self.k_shots))
                        self.prompt_data_all.extend([data_view_tmp[i] for i in indices])

                        for i in indices:
                            with open(prompt_save_dir, "a") as f:
                                f.write(data_view_tmp[i]['img_path'] + '\n')
            else:
                for cls_name in self.cls_names:
                    data_tmp = meta_train_info.get(cls_name, [])
                    if len(data_tmp) == 0:
                        continue
                    indices = rng.choice(len(data_tmp), size=self.k_shots, replace=(len(data_tmp) < self.k_shots))
                    self.prompt_data_all.extend([data_tmp[i] for i in indices])

                    for i in indices:
                        with open(prompt_save_dir, "a") as f:
                            f.write(data_tmp[i]['img_path'] + '\n')

        self.length = len(self.prompt_data_all)

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        data = self.prompt_data_all[index]
        img_path = data['img_path']
        mask_path = data.get('mask_path', "")
        cls_name = data.get('cls_name', "")
        specie_name = data.get('specie_name', "")
        anomaly = int(data.get('anomaly', 0))
        view_id = data.get('view_id', '0')

        if len(self.view_list) > 1:
            parts = img_path.split('/')
            sample_id = (parts[-3] + parts[-2]) if len(parts) >= 3 else os.path.splitext(os.path.basename(img_path))[0]
        else:
            sample_id = os.path.splitext(os.path.basename(img_path))[0]

        img = _ensure_rgb(_safe_open_image(os.path.join(self.root, img_path)))

        if anomaly == 0:
            img_mask = _build_zero_mask_like(img)
        else:
            img_mask = _load_mask(self.root, mask_path, img)

        img = self.transform(img) if self.transform is not None else img
        img_mask = self.target_transform(img_mask) if self.target_transform is not None and img_mask is not None else img_mask
        img_mask = [] if img_mask is None else img_mask

        return {
            'img': img,
            'img_mask': img_mask,
            'cls_name': cls_name,
            'anomaly': anomaly,
            'view_id': view_id if len(self.view_list) > 1 else '0',
            'sample_id': sample_id,
            'img_path': os.path.join(self.root, img_path),
            "cls_id": self.class_name_map_class_id.get(cls_name, 0),
        }

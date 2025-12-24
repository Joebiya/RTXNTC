import bpy
import os
import re

# ================= 配置区域 =================
FBX_FILENAME = "GP_Build_P1_Building_06j.fbx"
TEXTURE_ROOT_DIR = "GP_Build_P1_Building_06j/textures"

OUTPUT_DIR = "gltf_output"
GLTF_FILENAME = "GP_Build_P1_Building_06j.gltf" 

# 特殊映射表
MANUAL_MAPPING = {
    "MI_Build_P1_Building_06q": "T_Tiling_Wall_005_d.tga",  
}

# ================= 核心逻辑 =================

def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)

def get_all_texture_files(root_dir):
    image_files = {} 
    abs_root = os.path.join(os.getcwd(), root_dir)
    if not os.path.exists(abs_root):
        print(f"[Error] Texture root folder not found: {abs_root}")
        return {}

    print(f"--- Scanning folder: {root_dir} ---")
    for dirpath, _, filenames in os.walk(abs_root):
        for f in filenames:
            if f.lower().endswith(('.tga', '.png', '.jpg', '.jpeg', '.tif', '.tiff')):
                full_path = os.path.join(dirpath, f)
                image_files[f.lower()] = full_path
    return image_files

def find_best_match(material_name, all_files_dict, map_type):
    # 0. 优先检查手动映射
    if map_type == "color" and material_name in MANUAL_MAPPING:
        target_file = MANUAL_MAPPING[material_name].lower()
        if target_file in all_files_dict:
            return all_files_dict[target_file]

    # 1. 清洗材质名
    clean_mat = material_name
    prefixes = ["MI_", "M_", "Mat_"]
    for p in prefixes:
        if clean_mat.startswith(p): clean_mat = clean_mat[len(p):]
    suffixes = ["_Mat", "_Inst", "(Instance)"]
    for s in suffixes:
        if clean_mat.endswith(s): clean_mat = clean_mat[:-len(s)]
    clean_mat = re.sub(r'_V\d+$', '', clean_mat, flags=re.IGNORECASE)
    
    # 2. 定义关键词
    if map_type == "color":
        keywords = ["basemap", "basecolor", "albedo", "diffuse", "color", "_d", "_c"]
        avoid = ["normal", "mask", "specular", "roughness", "_n", "_s", "_r", "_nor"]
    elif map_type == "normal":
        keywords = ["normal", "nrm", "_n", "_nor"]
        avoid = ["basemap", "albedo", "mask", "_d", "_c", "_m", "_s"]
    
    clean_mat_lower = clean_mat.lower()
    candidates = []

    for f_lower_name, f_full_path in all_files_dict.items():
        if any(av in f_lower_name for av in avoid): continue
            
        score = 0
        if clean_mat_lower in f_lower_name: score += 10
        elif len(f_lower_name) > 10 and f_lower_name.replace(".tga","").replace("_d","") in clean_mat_lower: score += 5

        if score == 0: continue
        if any(kw in f_lower_name for kw in keywords): score += 5
        score -= len(f_lower_name) * 0.01 
        candidates.append((score, f_full_path))
    
    if not candidates: return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]

def setup_pbr_material(mat, all_texture_files):
    if not mat.use_nodes: mat.use_nodes = True
    if "Default" in mat.name or "Shadow" in mat.name: return

    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = nodes.get('Principled BSDF')
    if not bsdf: return

    print(f"Configuring: {mat.name}")
    
    # Color
    color_path = find_best_match(mat.name, all_texture_files, "color")
    if color_path:
        tex_node = nodes.new('ShaderNodeTexImage')
        tex_node.image = bpy.data.images.load(color_path)
        if 'Base Color' in bsdf.inputs:
            links.new(bsdf.inputs['Base Color'], tex_node.outputs['Color'])

    # Normal
    normal_path = find_best_match(mat.name, all_texture_files, "normal")
    if normal_path:
        tex_node = nodes.new('ShaderNodeTexImage')
        tex_node.image = bpy.data.images.load(normal_path)
        tex_node.image.colorspace_settings.name = 'Non-Color'
        norm_node = nodes.new('ShaderNodeNormalMap')
        if 'Normal' in bsdf.inputs:
            links.new(norm_node.inputs['Color'], tex_node.outputs['Color'])
            links.new(bsdf.inputs['Normal'], norm_node.outputs['Normal'])

def process():
    clear_scene()
    print(">>> Step 1: Indexing Textures...")
    all_textures = get_all_texture_files(TEXTURE_ROOT_DIR)
    
    print(">>> Step 2: Importing FBX...")
    bpy.ops.import_scene.fbx(filepath=os.path.join(os.getcwd(), FBX_FILENAME))
    
    print(">>> Step 3: Linking Materials...")
    processed_materials = set()
    for obj in bpy.context.selected_objects:
        if obj.type == 'MESH':
            for slot in obj.material_slots:
                if slot.material and slot.material.name not in processed_materials:
                    setup_pbr_material(slot.material, all_textures)
                    processed_materials.add(slot.material.name)

    output_abs_path = os.path.join(os.getcwd(), OUTPUT_DIR)
    if not os.path.exists(output_abs_path):
        os.makedirs(output_abs_path)
        
    final_path = os.path.join(output_abs_path, GLTF_FILENAME)
    
    print(f">>> Step 4: Exporting GLTF Separate to [{OUTPUT_DIR}] folder...")
    
    bpy.ops.export_scene.gltf(
        filepath=final_path, 
        export_format='GLTF_SEPARATE'
    )
    print(f"--- Done! Check the '{OUTPUT_DIR}' folder. ---")

if __name__ == "__main__":
    process()
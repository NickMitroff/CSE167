import json
import numpy as np
import buffer
import math
import os
import slangpy as spy
import trimesh
from PIL import Image

SPHERE = 0  # Must match Slang's ShapeType in hw3_common.slang
TRIANGLE_MESH = 1

def parse_triangle_mesh(filename):
    if filename.lower().endswith('.ply'):
        mesh = trimesh.load_mesh(filename, process=False)

        vertices = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.uint32)
        vertex_normals = np.asarray(
            mesh.vertex_normals, dtype=np.float32)

    else:
        with open(filename) as f:
            print("loading mesh...")
            print(filename)
            mesh = json.load(f)

        vertices = np.array(mesh['vertices'], dtype=np.float32)
        faces = np.array(mesh['faces'], dtype=np.uint32)

        if 'vertex_normals' in mesh:
            vertex_normals = np.array(
                mesh['vertex_normals'], dtype=np.float32)
        else:
            # Generate smooth vertex normals.
            tri_mesh = trimesh.Trimesh(
                vertices=vertices,
                faces=faces,
                process=False)
            vertex_normals = np.asarray(
                tri_mesh.vertex_normals, dtype=np.float32)

    max = np.finfo(np.float32).max
    min = np.finfo(np.float32).min
    mins = np.full(len(vertices), fill_value=max)
    maxs = np.full(len(vertices), fill_value=min)
    # initial values need to be floats, not ints, otherwise it breaks
    min_principal_directions = np.full(shape=(len(vertices), 3), fill_value=0.001)
    max_principal_directions = np.full(shape=(len(vertices), 3), fill_value=0.001)

    U = np.zeros(shape=(len(vertices), 3))
    V = np.zeros(shape=(len(vertices), 3))

    for i in range(len(vertices)):
        if np.abs(vertex_normals[i][0]) > 0.99:
            u = np.cross(vertex_normals[i], [0, 1, 0])
        else:
            u = np.cross(vertex_normals[i], [1, 0, 0])
        u = u / np.linalg.norm(u)
        U[i] = u

        V[i] = np.cross(vertex_normals[i], U[i])
    
    II = np.zeros(shape=(len(vertices), 2, 2))
    W = np.zeros(len(vertices))

    for face in faces:
        v0 = face[0]
        v1 = face[1]
        v2 = face[2]

        p0 = vertices[v0]
        p1 = vertices[v1]
        p2 = vertices[v2]

        e0 = p2 - p1
        e1 = p0 - p2
        e2 = p1 - p0

        area = 0.5 * np.linalg.norm(np.cross(e0, e1))
        # skip degenerate triangles
        if area == 0: 
            continue
        w = area / 3
        
        n0 = vertex_normals[v0]
        n1 = vertex_normals[v1]
        n2 = vertex_normals[v2]

        dn0 = n2 - n1
        dn1 = n0 - n2
        dn2 = n1 - n0

        nf = np.cross(e0, e1) / np.linalg.norm(np.cross(e0, e1))

        # the coordinate system based in the tangent plane of this triangle
        uf = e0 / np.linalg.norm(e0)
        vf = np.cross(nf, uf)

        uk = [np.dot(e0, uf), np.dot(e1, uf), np.dot(e2, uf)]
        vk = [np.dot(e0, vf), np.dot(e1, vf), np.dot(e2, vf)]
        duk = [np.dot(dn0, uf), np.dot(dn1, uf), np.dot(dn2, uf)]
        dvk = [np.dot(dn0, vf), np.dot(dn1, vf), np.dot(dn2, vf)]

        # we want to solve for the derivative of the surface, 
        # which Rusinekiewicz does by solving for the "second fundamental tensor"
        # Multiplying this tensor by any vector in the tangent plane
        # gives us the derivative of the normal in that direction (which is also a vector in the tangent plane)
        # But, since we computed those vectors already, we can instead use them to solve for the tensor:
        M = np.empty(shape=(3,3))
        for i in range(len(uk)):
            M += [
                [uk[i] * uk[i], uk[i] * vk[i], 0],
                [uk[i] * vk[i], uk[i] * uk[i] + vk[i] * vk[i], uk[i] * vk[i]],
                [0, uk[i] * vk[i], vk[i] * vk[i]]
            ]
        r = np.empty(shape=(3,1))
        for i in range(len(uk)):
            r += [
                [uk[i] * duk[i]],
                [vk[i] * duk[i] + uk[i] * dvk[i]],
                [vk[i] * dvk[i]]
            ]

        af, bf, cf = np.linalg.solve(M, r)
        

        # now, for each vertex, we express the tensor in that vertex's tangent plane
        # we stored the tangent vectors in uk and vk
        # we also want to weight each vertex's contribution to the principal curve directions
        # based on the area of the triangle
        for i in face:
            N = vertex_normals[i]
            U_prime = U[i] - np.dot(U[i], nf) * (N + nf) / (1 + np.dot(N, nf))
            V_prime = V[i] - np.dot(V[i], nf) * (N + nf) / (1 + np.dot(N, nf))
            c1 = np.dot(U_prime, uf)
            s1 = np.dot(U_prime, vf)
            c2 = np.dot(V_prime, uf)
            s2 = np.dot(V_prime, vf)

            a = af * c1 * c1 + 2 * bf * c1 * s1 + cf * s1 * s1
            b = af * c1 * c2 + bf * (c1 * s2 + s1 * c2) + cf * s1 * s2
            c = af * c2 * c2 + 2 * bf * c2 * s2 + cf * s2 * s2

            II[i] += np.array([[a, b], [b, c]]).reshape(2, 2) * w
            W[i] += w


    # now that we've computed the tensor II for each vertex
    # by adding each face's contribution,
    # we can use the eigenvectors of the tensor to get the principal curvature directions
    for i in range(len(vertices)):
        if W[i] == 0:
            continue
        tensor = II[i] / W[i]
        vals, vecs = np.linalg.eigh(tensor)
        # numpy eigh returns the vectors as columns, not rows, so we have to be careful with how we index vecs
        # we also need to convert the 2D eigenvectors back into 3D tangent space
        X_min = vecs[0, 0] * U[i] + vecs[1, 0] * V[i]
        X_max = vecs[0, 1] * U[i] + vecs[1, 1] * V[i]
        min_principal_directions[i] = X_min[0]
        max_principal_directions[i] = X_max[0]

    return vertices, faces, vertex_normals, min_principal_directions, max_principal_directions

def compose_transformations(transformations):
    """
        Given a list of transformations, compose them into a matrix.
    """
    # HW 3.4: copy paste your HW2.3 code here

    F = np.eye(4, dtype=np.float32)

    for transform in transformations:
        # HW 2.3 TODO: your code here
        # Now, the transformations are all 4x4 matrices
        S = np.eye(4,dtype=np.float32) #scale
        R = np.eye(4,dtype=np.float32) #rotation
        T = np.eye(4,dtype=np.float32) #translation

        #Set Up the Matrix of the given transform.
        if 'scale' in transform:
            # print('applying scale')
            S[0,0] = transform['scale'][0]
            S[1,1] = transform['scale'][1]
            S[2,2] = transform['scale'][2]

        if 'translate' in transform:
            # print('applying translate')
            T[0, 3] = transform['translate'][0]
            T[1, 3] = transform['translate'][1]
            T[2, 3] = transform['translate'][2]

        if 'rotate_x' in transform:
            # print('applying rotate_x')
            angle = math.radians(transform['rotate_x'][0])
            R[1,1] = math.cos(angle) 
            R[1,2] = -math.sin(angle)
            R[2,1] = math.sin(angle)
            R[2,2] = math.cos(angle)

        if 'rotate_y' in transform:
            # print(f'applying rotate_y: {transform['rotate_y'][0]}')
            angle = math.radians(transform['rotate_y'][0])
            R[0,0] = math.cos(angle) 
            R[0,2] = math.sin(angle)
            R[2,0] = -math.sin(angle)
            R[2,2] = math.cos(angle)

        if 'rotate_z' in transform:
            # print('applying rotate_z')
            angle = math.radians(transform['rotate_z'][0])
            R[0,0] = math.cos(angle) 
            R[0,1] = -math.sin(angle)
            R[1,0] = math.sin(angle)
            R[1,1] = math.cos(angle)

        if 'lookat' in transform: 
            # print('applying lookat')
            # build lookat transformation matrix (see hw2 page 12)
            p = np.array(transform['lookat']['position'])
            t = np.array(transform['lookat']['target'])
            u = np.array(transform['lookat']['up'])
            d = (t - p) / np.linalg.norm(t - p)
            r = np.cross(d, u) / np.linalg.norm(np.cross(d, u))
            u_prime = np.cross(r, d)

            F[0, 0] = r[0]
            F[1, 0] = r[1]
            F[2, 0] = r[2]
            F[0, 1] = u_prime[0]
            F[1, 1] = u_prime[1]
            F[2, 1] = u_prime[2]
            F[0, 2] = -d[0]
            F[1, 2] = -d[1]
            F[2, 2] = -d[2]
            F[0, 3] = p[0]
            F[1, 3] = p[1]
            F[2, 3] = p[2]

            

        # each iteration of this loop only includes one of the transforms
        # so we need to apply just the transforms that were set to F
        # because S H R and T were initialized as the identity matrix
        # they wont do anything unless we've set their values in this loop iteration
        A = S @ R
        # select the top left 3x3 of the matrix to transfer over
        # (this might be off by one idk)
        T[0:3, 0:3] = A[0:3, 0:3]
        F = T @ F

    return F

def interpolate_transformation(transform_keyframes, t):
    # HW 3.4: copy your HW2.4 code here.

    # create a new transform from the two keyframes
    interp_transforms = []
    def interpolate(w, x0, x1):
        return (1 - w)*x0 + w*x1
    
    k0 = None
    k1 = None
    if len(transform_keyframes) == 0:
            return []
    for keyframe in range(len(transform_keyframes) - 1):
        k0 = transform_keyframes[keyframe]
        k1 = transform_keyframes[keyframe+1]
        if(t > k0["time"] and t < k1["time"]):
            break
    
    w = (t-k0["time"])/(k1["time"]-k0["time"])
    tfArray = k0["transform"]
    for idx in range(len(tfArray)):
        if "rotate_x" in tfArray[idx]:
            interp_transforms.append({"rotate_x": [interpolate(w,k0["transform"][idx]["rotate_x"][0], 
                                                        k1["transform"][idx]["rotate_x"][0])]})
        if "rotate_y" in tfArray[idx]:
            interp_transforms.append({"rotate_y": [interpolate(w,k0["transform"][idx]["rotate_y"][0], 
                                                        k1["transform"][idx]["rotate_y"][0])]})
        if "rotate_z" in tfArray[idx]:
            interp_transforms.append({"rotate_z": [interpolate(w,k0["transform"][idx]["rotate_z"][0], 
                                                        k1["transform"][idx]["rotate_z"][0])]})
        if "lookat" in tfArray[idx]:
            #TODO: implement this (it has to interpolate position, target, and up dir)
            lookat_0 = k0["transform"][idx]["lookat"]
            lookat_1 = k1["transform"][idx]["lookat"]
            interp_transforms.append({"lookat": {
                "position": [interpolate(w,lookat_0["position"][0],lookat_1["position"][0]),
                                interpolate(w,lookat_0["position"][1],lookat_1["position"][1]),
                                interpolate(w,lookat_0["position"][2],lookat_1["position"][2])],
                "target": [interpolate(w,lookat_0["target"][0],lookat_1["target"][0]),
                                interpolate(w,lookat_0["target"][1],lookat_1["target"][1]),
                                interpolate(w,lookat_0["target"][2],lookat_1["target"][2])],
                "up": [interpolate(w,lookat_0["up"][0],lookat_1["up"][0]),
                        interpolate(w,lookat_0["up"][1],lookat_1["up"][1]),
                        interpolate(w,lookat_0["up"][2],lookat_1["up"][2])]}})

        if "scale" in tfArray[idx]:
            interp_transforms.append({"scale": [interpolate(w,k0["transform"][idx]["scale"][0], k1["transform"][idx]["scale"][0]),
                                            interpolate(w,k0["transform"][idx]["scale"][1], k1["transform"][idx]["scale"][1]),
                                            interpolate(w,k0["transform"][idx]["scale"][2], k1["transform"][idx]["scale"][2])]})
        if "translate" in tfArray[idx]:
            interp_transforms.append({"translate": [interpolate(w,k0["transform"][idx]["translate"][0], k1["transform"][idx]["translate"][0]),
                                            interpolate(w,k0["transform"][idx]["translate"][1], k1["transform"][idx]["translate"][1]),
                                            interpolate(w,k0["transform"][idx]["translate"][2], k1["transform"][idx]["translate"][2])]})
    return interp_transforms

def get_transformation(obj, t):
    transforms = obj.get('transform', [])
    if 'transform_keyframes' in obj:
        transforms = interpolate_transformation(
            obj['transform_keyframes'], t)
    return compose_transformations(transforms)

def build_bvh(vertices, faces, triangle_offset, bvh_nodes):
    # A recursive BVH builder that split the longest axis
    # using the median of the centroids. The leaf nodes
    # have maximum of 4 triangles.

    assert(len(faces) > 0)
    # Needs a copy because we will sort them during the recursion
    faces = faces.copy()
    centers = vertices[faces].mean(axis=1)

    def build(begin, end):
        node_id = len(bvh_nodes)
        # Important: append a node first
        # before the recursion, so that the order
        # is "preorder" 
        bvh_nodes.append(None)

        # Bounding box of all triangles in this node
        points = vertices[faces[begin:end]].reshape(-1, 3)
        bbox_min = points.min(axis=0)
        bbox_max = points.max(axis=0)

        # Stop recursion if the node has fewer than 4 triangles
        is_leaf = end - begin <= 4
        if not is_leaf:
            # Find the longest axis
            c = centers[begin:end]
            axis = np.argmax(c.max(axis=0) - c.min(axis=0))

            # Sort triangles by their centroids
            order = np.argsort(c[:, axis])
            faces[begin:end] = faces[begin:end][order]
            centers[begin:end] = c[order]

            # Split
            mid = (begin + end) // 2
            build(begin, mid)
            build(mid, end)

        bvh_nodes[node_id] = {
            'bbox_min': bbox_min,
            'bbox_max': bbox_max,
            'next_index': len(bvh_nodes),
            'triangle_begin': triangle_offset + begin,
            'triangle_end': triangle_offset + end,
            'is_leaf': is_leaf
        }

        return node_id

    root = build(0, len(faces))
    return root, faces

# Bayer matrix for ordered dithering
def formBayers_Matrix(twoN):
    #Form Bayers Matrix for ordered dithering
    n = twoN/2
    if(n <= 1): return np.array([[0,2],[3,1]], dtype=np.float32)

    M = 4.0 * formBayers_Matrix(n)
    m1 = M + np.full(M.shape, 0, dtype=np.float32)
    m2 = M + np.full(M.shape, 2, dtype=np.float32)
    m3 = M + np.full(M.shape, 3, dtype=np.float32)
    m4 = M + np.full(M.shape, 1, dtype=np.float32)

    row1 = np.hstack((m1, m2),dtype=np.float32)
    row2 = np.hstack((m3, m4),dtype=np.float32)
    bayers = np.vstack((row1, row2),dtype=np.float32)
    bayers = bayers / (twoN * twoN)
    return bayers

def upload_scene(filename, module, slang_device, use_bvh = False):
    with open(filename) as f:
        scene = json.load(f)

    background = scene.get('background', (0.5, 0.5, 0.5))

    camera = {'cam_to_world': np.eye(4, dtype=np.float32),
              'fov_x': 90.0}

    if 'camera' in scene:
        camera['cam_to_world'] = \
            get_transformation(scene['camera'], 0.0)
        camera['fov_x'] = scene['camera'].get('fov_x', 90.0)

    # Triangle meshes loading + BVH building
    mesh_descs = []
    vertices_list = []
    normals_list = []
    triangles_list = []
    bvh_nodes = []

    min_principal_directions_list = []
    max_principal_directions_list = []

    vertex_offset = 0
    triangle_offset = 0

    bayersSize = 16
    bayersMatrix = formBayers_Matrix(bayersSize)
    print(bayersMatrix)
    bayersMatrix = np.ascontiguousarray(bayersMatrix.flatten(), dtype=np.float32)
    print(bayersMatrix)

    scene_dir = os.path.dirname(filename)

    for mesh_data in scene.get('meshes', []):
        mesh_filename = os.path.join(
            scene_dir, mesh_data['filename'])
        vertices, faces, vertex_normals, min_principal_directions, max_principal_directions = \
            parse_triangle_mesh(mesh_filename)

        # Construct the BVH and reorder triangles
        # The returned faces is a copy of our
        # original faces.
        if use_bvh:
            bvh_root_index, faces = build_bvh(
                vertices, faces, triangle_offset, bvh_nodes)
        else:
            bvh_root_index = 0

        mesh_descs.append({
            'vertex_offset': vertex_offset,
            'triangle_begin': triangle_offset,
            'triangle_end': triangle_offset + len(faces),
            'bvh_root_index': bvh_root_index
        })

        vertices_list.append(vertices)
        normals_list.append(vertex_normals)
        triangles_list.append(faces)

        min_principal_directions_list.append(min_principal_directions)
        max_principal_directions_list.append(max_principal_directions)

        vertex_offset += len(vertices)
        triangle_offset += len(faces)

    # Merge into global arrays
    if len(mesh_descs) > 0:
        vertices = np.concatenate(vertices_list).astype(np.float32)
        normals = np.concatenate(normals_list).astype(np.float32)
        triangles = np.concatenate(triangles_list).astype(np.uint32)

        min_principals = np.concatenate(min_principal_directions_list).astype(np.float32)
        max_principals = np.concatenate(max_principal_directions_list).astype(np.float32)
    else:
        # Use dummy entries if the scene has no meshes
        vertices = np.zeros((1, 3), dtype=np.float32)
        normals = np.zeros((1, 3), dtype=np.float32)
        triangles = np.zeros((1, 3), dtype=np.uint32)

        min_principals = np.zeros((1, 3), dtype=np.float32)
        max_principals = np.zeros((1, 3), dtype=np.float32)

    # Parse object instances.
    spheres = []
    shapes = []

    for obj in scene['objects']:
        if obj['type'] == 'sphere':
            shape_type = SPHERE
            shape_index = len(spheres)
            spheres.append({
                'center': obj['center'],
                'radius': obj['radius']
            })
        elif obj['type'] == 'mesh':
            shape_type = TRIANGLE_MESH
            shape_index = obj['index']
        else:
            raise ValueError(f"Unknown shape type: {obj['type']}")

        obj_to_world = get_transformation(obj, 0.0)
        world_to_obj = np.linalg.inv(obj_to_world)

        shapes.append({
            'type': shape_type,
            'index': shape_index,
            'Kd': obj['Kd'],
            'Kr': obj['Kr'],
            'world_to_obj': world_to_obj,
            'obj_to_world': obj_to_world
        })

    lights = scene['lights']

    def create_Kd_texture(slang_device, material, scene_dir):
            if 'texture' in material:
                filename = os.path.join(scene_dir, material['texture'])
                rgba = np.asarray(
                    Image.open(filename).convert('RGBA'),
                    dtype=np.uint8)
            else:
                color = material['Kd']
                rgba = np.array(
                    [[[*color, 1.0]]], dtype=np.float32)
                rgba = np.uint8(np.round(np.clip(rgba, 0, 1) * 255))
    
            height, width = rgba.shape[:2]

            main_tex = slang_device.create_texture(
                width=width,
                height=height,
                format=spy.Format.rgba8_unorm_srgb,
                usage=spy.TextureUsage.shader_resource,
                data=np.array(rgba, dtype=np.uint8, copy=True, order='C').ravel()
            )

            if 'hatching_texture' in material:
                filename = os.path.join(scene_dir, material['hatching_texture'])
                rgba = np.asarray(
                    Image.open(filename).convert('RGBA'),
                    dtype=np.uint8)
            else:
                color = material['hatching_Kd']
                rgba = np.array(
                    [[[*color, 1.0]]], dtype=np.float32)
                rgba = np.uint8(np.round(np.clip(rgba, 0, 1) * 255))

            height, width = rgba.shape[:2]

            hatching_tex = slang_device.create_texture(
                width=width,
                height=height,
                format=spy.Format.rgba8_unorm_srgb,
                usage=spy.TextureUsage.shader_resource,
                data=np.array(rgba, dtype=np.uint8, copy=True, order='C').ravel()
            )

            if 'hatching_texture_dark' in material:
                filename = os.path.join(scene_dir, material['hatching_texture_dark'])
                rgba = np.asarray(
                    Image.open(filename).convert('RGBA'),
                    dtype=np.uint8)
            else:
                color = material['hatching_Kd']
                rgba = np.array(
                    [[[*color, 1.0]]], dtype=np.float32)
                rgba = np.uint8(np.round(np.clip(rgba, 0, 1) * 127))

            height, width = rgba.shape[:2]

            hatching_tex_dark = slang_device.create_texture(
                width=width,
                height=height,
                format=spy.Format.rgba8_unorm_srgb,
                usage=spy.TextureUsage.shader_resource,
                data=np.array(rgba, dtype=np.uint8, copy=True, order='C').ravel()
            )
    
            return [main_tex, hatching_tex, hatching_tex_dark]

    def get_uvs(mesh_dir):
        with open(os.path.join(os.path.dirname(filename), mesh_dir)) as f:
            mesh_data = json.load(f)
            uvs = np.asarray(mesh_data['vertex_uvs'], dtype=np.float32)
            return buffer.structured_typed_buffer_from_numpy(
                        slang_device, uvs, 'float2')

    
    if 'material' in scene:
        has_texture = True
        Kd_textures = create_Kd_texture(slang_device,
                                    scene['material'],
                                    os.path.dirname(filename))
            

        texture_uvs = [
            get_uvs(mesh['filename'])
            for mesh in scene['meshes']
        ]
    else: 
        has_texture = False

    max_depth = scene.get('max_depth', 20)
    bindings = {
        'background': spy.float3(background),
        'camera': camera,
        'shapes': buffer.create_structured_buffer(
            slang_device, module.Shape, shapes),
        'num_shapes': len(shapes),
        'spheres': buffer.create_structured_buffer(
            slang_device, module.Sphere, spheres),
        'meshes': buffer.create_structured_buffer(
            slang_device, module.TriangleMesh, mesh_descs),
        'vertices': buffer.structured_typed_buffer_from_numpy(
            slang_device, vertices, 'float3'),
        'vertex_normals': buffer.structured_typed_buffer_from_numpy(
            slang_device, normals, 'float3'),
        'min_principal_directions': buffer.structured_typed_buffer_from_numpy(
            slang_device, min_principals, 'float3'),
        'max_principal_directions': buffer.structured_typed_buffer_from_numpy(
            slang_device, max_principals, 'float3'),
        'triangles': buffer.structured_typed_buffer_from_numpy(
            slang_device, triangles, 'uint3'),
        'bvh_nodes': buffer.create_structured_buffer(
            slang_device, module.BVHNode, bvh_nodes),
        'lights': buffer.create_structured_buffer(
            slang_device, module.PointLight, lights),
        'num_lights': len(lights),
        'max_depth': max_depth,
        'has_texture': has_texture,
        'bayersMatrix': buffer.structured_typed_buffer_from_numpy(
            slang_device, bayersMatrix, 'float'),
        'MatrixSize': bayersSize
    }

    if has_texture:
        bindings.update({
            'Kd_texture': Kd_textures[0],
            'hatching_texture': Kd_textures[1],
            'hatching_texture_dark': Kd_textures[2],
            'vertex_uvs': texture_uvs[0] 
        })
        # bindings['Kd_texture'] = Kd_textures[0],
        # bindings['hatching_texture'] = Kd_textures[1],
        # bindings['vertex_uvs'] = texture_uvs[0],

    return bindings, scene, shapes

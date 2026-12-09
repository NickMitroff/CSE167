import slangpy as spy
import device
import buffer
import window
import math
import time
import statistics
import numpy as np
import image
from PIL import Image
import os
from . import hw3_scene
import json

def hw3_1(args):
    slang_device = spy.create_device()
    compute_shader = device.load_compute_shader(slang_device, 'hw3/hw3_1.slang')
    img = buffer.create_texture_2d(slang_device, args.width, args.height)

    with open(args.scene) as f:
        scene = json.load(f)

    background = scene.get('background', (0.5, 0.5, 0.5))

    spheres = [
        {'center': obj['center'], 'radius': obj['radius']}
        for obj in scene['objects']
        if obj['type'] == 'sphere'
    ]

    bindings = {
        'background': spy.float3(background),
        'spheres': buffer.create_structured_buffer(
            slang_device, compute_shader.module.Sphere, spheres),
        'num_spheres': len(spheres)
    }

    def render(command_encoder, bindings, img):
        compute_shader.kernel.dispatch(
            thread_count=[args.width, args.height, 1],
            command_encoder=command_encoder,
            image=img,
            **bindings,
        )

    if args.output == None:
        app = window.App(slang_device, img)
        app.run(bindings, render)
    else:
        command_encoder = slang_device.create_command_encoder()
        render(command_encoder, bindings, img)
        submit_id = slang_device.submit_command_buffer(
            command_encoder.finish()
        )
        # explicit synchronization
        slang_device.wait_for_submit(submit_id)
        image.save_png(args.output, img.to_numpy())

def hw3_2(args):
    slang_device = spy.create_device()
    compute_shader = device.load_compute_shader(slang_device, 'hw3/hw3_2.slang')
    img = buffer.create_texture_2d(slang_device, args.width, args.height)

    bindings, _, _ = hw3_scene.upload_scene(
        args.scene, compute_shader.module, slang_device)

    def render(command_encoder, bindings, img):
        # Launch the kernel 
        compute_shader.kernel.dispatch(
            thread_count=[args.width, args.height, 1],
            command_encoder=command_encoder,
            image=img,
            **bindings,
        )

    if args.output == None:
        app = window.App(slang_device, img)
        app.run(bindings, render)
    else:
        command_encoder = slang_device.create_command_encoder()
        render(command_encoder, bindings, img)
        submit_id = slang_device.submit_command_buffer(
            command_encoder.finish()
        )
        # explicit synchronization
        slang_device.wait_for_submit(submit_id)
        image.save_png(args.output, img.to_numpy())

def hw3_3(args):
    slang_device = spy.create_device()
    compute_shader = device.load_compute_shader(slang_device, 'hw3/hw3_3.slang')
    img = buffer.create_texture_2d(slang_device, args.width, args.height)

    bindings, _, _ = hw3_scene.upload_scene(
        args.scene, compute_shader.module, slang_device)

    def render(command_encoder, bindings, img):
        compute_shader.kernel.dispatch(
            thread_count=[args.width, args.height, 1],
            command_encoder=command_encoder,
            image=img,
            **bindings,
        )

    if args.output == None:
        app = window.App(slang_device, img)
        app.run(bindings, render)
    else:
        command_encoder = slang_device.create_command_encoder()
        render(command_encoder, bindings, img)
        submit_id = slang_device.submit_command_buffer(
            command_encoder.finish()
        )
        # explicit synchronization
        slang_device.wait_for_submit(submit_id)
        image.save_png(args.output, img.to_numpy())

def hw3_4(args):
    slang_device = spy.create_device()
    compute_shader = device.load_compute_shader(slang_device, 'hw3/hw3_4.slang')
    img = buffer.create_texture_2d(slang_device, args.width, args.height)

    bindings, scene, shapes = hw3_scene.upload_scene(
        args.scene, compute_shader.module, slang_device)

    def update_scene(t,
                     bindings,
                     scene,
                     shapes,
                     module,
                     slang_device):
        # Update the bindings & shapes in-place
        # the caller is responsible for passing the arrays/dictionaries

        # Interpolate the animation
        for i, obj in enumerate(scene['objects']):
            M = hw3_scene.get_transformation(obj, t)
            shapes[i]['obj_to_world'] = M
            shapes[i]['world_to_obj'] = np.linalg.inv(M)
        # Update the GPU buffer for shapes
        bindings['shapes'] = buffer.create_structured_buffer(
            slang_device, module.Shape, shapes)
        # Interpolate the animation for camera
        camera = scene.get('camera', {})
        bindings['camera']['cam_to_world'] = \
            hw3_scene.get_transformation(camera, t)

    duration = scene.get('duration', 0.0)

    def update(t, bindings):
        if duration > 0:
            t = t % duration
            update_scene(t, bindings, scene, shapes,
                         compute_shader.module, slang_device)
        return bindings

    def render(command_encoder, bindings, img):
        compute_shader.kernel.dispatch(
            thread_count=[args.width, args.height, 1],
            command_encoder=command_encoder,
            image=img,
            **bindings,
        )

    if args.output == None:
        app = window.App(slang_device, img)
        app.run(bindings, render, update)
    else:
        t = args.time % duration if \
            hasattr(args, 'time') and duration > 0 else 0.0
        update(t, bindings)
        command_encoder = slang_device.create_command_encoder()
        render(command_encoder, bindings, img)
        submit_id = slang_device.submit_command_buffer(
            command_encoder.finish()
        )
        # explicit synchronization
        slang_device.wait_for_submit(submit_id)
        image.save_png(args.output, img.to_numpy())

def hw3_5(args):
    slang_device = spy.create_device()
    compute_shader = device.load_compute_shader(slang_device, 'hw3/hw3_5.slang')
    img = buffer.create_texture_2d(slang_device, args.width, args.height)

    bindings, scene, shapes = hw3_scene.upload_scene(
        args.scene, compute_shader.module, slang_device)

    def update_scene(t,
                     bindings,
                     scene,
                     shapes,
                     module,
                     slang_device):
        # Update the bindings & shapes in-place
        # the caller is responsible for passing the arrays/dictionaries

        # Interpolate the animation
        for i, obj in enumerate(scene['objects']):
            M = hw3_scene.get_transformation(obj, t)
            shapes[i]['obj_to_world'] = M
            shapes[i]['world_to_obj'] = np.linalg.inv(M)
        # Update the GPU buffer for shapes
        bindings['shapes'] = buffer.create_structured_buffer(
            slang_device, module.Shape, shapes)
        # Interpolate the animation for camera
        camera = scene.get('camera', {})
        bindings['camera']['cam_to_world'] = \
            hw3_scene.get_transformation(camera, t)

    duration = scene.get('duration', 0.0)

    def update(t, bindings):
        if duration > 0:
            t = t % duration
            update_scene(t, bindings, scene, shapes,
                         compute_shader.module, slang_device)
        return bindings

    def render(command_encoder, bindings, img):
        compute_shader.kernel.dispatch(
            thread_count=[args.width, args.height, 1],
            command_encoder=command_encoder,
            image=img,
            **bindings,
        )

    if args.output == None:
        app = window.App(slang_device, img)
        app.run(bindings, render, update)
    else:
        t = args.time % duration if \
            hasattr(args, 'time') and duration > 0 else 0.0
        update(t, bindings)
        command_encoder = slang_device.create_command_encoder()
        render(command_encoder, bindings, img)
        submit_id = slang_device.submit_command_buffer(
            command_encoder.finish()
        )
        # explicit synchronization
        slang_device.wait_for_submit(submit_id)
        image.save_png(args.output, img.to_numpy())

def hw3_6(args):
    slang_device = spy.create_device()
    compute_shader = device.load_compute_shader(slang_device, 'hw3/hw3_6.slang')

    # The outline shader takes in a buffer of contour data and uses it to draw outlines
    # We can use an image depth buffer to do image-space methods
    # https://cseweb.ucsd.edu/~tzli/cse167/fa2026/lectures/20_nonphotorealistic_rendering.pdf
    outline_shader = device.load_compute_shader(slang_device, 'hw3/hw3_6.slang', 'outline')
    halftone_shader = device.load_compute_shader(slang_device,'hw3/hw3_6.slang', 'halftone')

    img = buffer.create_texture_2d(slang_device, args.width, args.height)

    bindings, scene, shapes = hw3_scene.upload_scene(
        args.scene, compute_shader.module, slang_device, use_bvh=True)

    # Allocate the image depth buffer
    depth_buffer = spy.Tensor.empty(
            slang_device, shape=(args.width * args.height,), dtype='float')
    curvature_buffer = spy.Tensor.empty(
            slang_device, shape=(args.width * args.height,), dtype='float')

    #Allocate the dither matrix buffer
    matrix_buffer = bindings['bayersMatrix']
    matrix_size = bindings['MatrixSize']

    Kd_sampler = slang_device.create_sampler()

    # You can uncomment this code to disable interpolation
    # With interpolation on, my characters will look blurry
    # since they have low-res textures:
    
    Kd_sampler = slang_device.create_sampler(
        min_filter=spy.TextureFilteringMode.point,
        mag_filter=spy.TextureFilteringMode.point,
        mip_filter=spy.TextureFilteringMode.point,
    )

    
    
    def update_scene(t,
                     bindings,
                     scene,
                     shapes,
                     module,
                     slang_device):
        # Update the bindings & shapes in-place
        # the caller is responsible for passing the arrays/dictionaries

        # Interpolate the animation
        for i, obj in enumerate(scene['objects']):
            M = hw3_scene.get_transformation(obj, t)
            shapes[i]['obj_to_world'] = M
            shapes[i]['world_to_obj'] = np.linalg.inv(M)
        # Update the GPU buffer for shapes
        bindings['shapes'] = buffer.create_structured_buffer(
            slang_device, module.Shape, shapes)
        # Interpolate the animation for camera
        camera = scene.get('camera', {})
        bindings['camera']['cam_to_world'] = \
            hw3_scene.get_transformation(camera, t)
        bindings['time'] = t

    duration = scene.get('duration', 0.0)

    def update(t, bindings):
        if duration > 0:
            t = t % duration
            update_scene(t, bindings, scene, shapes,
                         compute_shader.module, slang_device)
        return bindings

    def render(command_encoder, bindings, img):
        compute_shader.kernel.dispatch(
            thread_count=[args.width, args.height, 1],
            command_encoder=command_encoder,
            image=img,
            depth_buffer = depth_buffer.storage,
            curvature_buffer = curvature_buffer.storage,
            Kd_sampler = Kd_sampler,
            **bindings,
        )

        halftone_shader.kernel.dispatch( 
                    thread_count=[args.width, args.height, 1],
                    command_encoder=command_encoder,
                    depth_buffer = depth_buffer.storage,
                    curvature_buffer = curvature_buffer.storage,
                    image=img,
                    **bindings,
                )

        outline_shader.kernel.dispatch( 
            thread_count=[args.width, args.height, 1],
            command_encoder=command_encoder,
            depth_buffer = depth_buffer.storage,
            curvature_buffer = curvature_buffer.storage,
            image=img,
            **bindings,
        )


    if args.output == None:
        app = window.App(slang_device, img)
        app.run(bindings, render, update)
    else:
        t = args.time % duration if \
            hasattr(args, 'time') and duration > 0 else 0.0
        update(t, bindings)
        command_encoder = slang_device.create_command_encoder()
        render(command_encoder, bindings, img)
        submit_id = slang_device.submit_command_buffer(
            command_encoder.finish()
        )
        # explicit synchronization
        slang_device.wait_for_submit(submit_id)
        image.save_png(args.output, img.to_numpy())

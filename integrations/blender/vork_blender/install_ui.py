# SPDX-License-Identifier: GPL-3.0-or-later
import bpy
from pathlib import Path
import subprocess
import tempfile
from . import bridge, runtime


class Install(bpy.types.Operator):
    bl_idname = 'vork.install'
    bl_label = 'Install vork for this user'
    bl_description = 'Download the official release and run setup, including optional GPU caches and OpenVDB'

    def invoke(self, context, event):
        try:
            runtime.asset()
        except RuntimeError as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        if not bpy.app.online_access:
            self.report({'ERROR'}, 'Allow Online Access in Preferences or unpack vork offline and set VORK_BIN.')
            return {'CANCELLED'}
        self.confirming = True
        return context.window_manager.invoke_confirm(
            self, event, title=f'Download vork {runtime.VERSION} from GitHub?',
            message='Run setup including GPU caches and OpenVDB for this user. Existing installs stay in place.',
            confirm_text='Download and install')

    def execute(self, context):
        if not getattr(self, 'confirming', False) or not bpy.app.online_access:
            return {'CANCELLED'}
        runtime.PRIVATE.parent.mkdir(parents=True, exist_ok=True)
        self.folder = tempfile.TemporaryDirectory(dir=runtime.PRIVATE.parent)
        self.path = Path(self.folder.name)/'install.log'
        self.log = self.path.open('wb')
        try:
            self.process = subprocess.Popen(
                [bridge.python_binary(), '-I', str(Path(runtime.__file__).resolve()), self.folder.name],
                stdin=subprocess.DEVNULL, stdout=self.log, stderr=subprocess.STDOUT,
                start_new_session=True, creationflags=runtime.FLAGS)
        except Exception as exc:
            self.log.close()
            self.folder.cleanup()
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        self.timer = context.window_manager.event_timer_add(.25, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if event.type == 'ESC':
            self.cancel(context)
            return {'CANCELLED'}
        if event.type != 'TIMER':
            return {'PASS_THROUGH'}
        status = self.process.poll()
        lines = self.path.read_text(errors='replace').splitlines()
        message = lines[-1] if lines else 'Preparing installation'
        if status is None:
            context.workspace.status_text_set('vork | ' + message + ' | Esc to cancel')
            return {'RUNNING_MODAL'}
        self.cleanup(context)
        if status:
            message = '\n'.join(lines[-4:]) or 'Installation failed. Check free space and your network.'
        self.report({'ERROR' if status else 'INFO'}, message)
        return {'CANCELLED'} if status else {'FINISHED'}

    def cleanup(self, context):
        context.workspace.status_text_set(None)
        context.window_manager.event_timer_remove(self.timer)
        self.log.close()
        self.folder.cleanup()

    def cancel(self, context):
        if not hasattr(self, 'process'):
            return
        try:
            bridge.stop_tree(self.process)
        finally:
            self.cleanup(context)

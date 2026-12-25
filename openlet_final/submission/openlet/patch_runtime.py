#!/usr/bin/env python3
"""Small runtime patches applied inside the submission image."""
from pathlib import Path


APP = Path("/root/letools-learning")


def patch_script_auto_test() -> None:
    p = APP / "kuavo_deploy/src/scripts/script_auto_test.py"
    s = p.read_text(encoding="utf-8")
    old1 = '''    except Exception as e:
        log_robot.error(f"机械臂初始化失败: {e}")
        return'''
    new1 = '''    except Exception as e:
        traceback.print_exc(file=sys.stdout)
        print(f"[script_auto_test] 机械臂初始化失败: {type(e).__name__}: {e}", flush=True)
        log_robot.error(f"机械臂初始化失败: {e}")
        return'''
    if old1 in s:
        s = s.replace(old1, new1)
    old2 = '''    except Exception as e:
        traceback.print_exc()
        log_robot.error(f"执行任务 {args.task} 时发生错误: {e}")'''
    new2 = '''    except Exception as e:
        traceback.print_exc(file=sys.stdout)
        print(f"[script_auto_test] 执行任务 {args.task} 时发生错误: {type(e).__name__}: {e}", flush=True)
        log_robot.error(f"执行任务 {args.task} 时发生错误: {e}")'''
    if old2 in s:
        s = s.replace(old2, new2)
    p.write_text(s, encoding="utf-8")


def patch_eval_menu() -> None:
    """Make menu 3 = auto_test, matching the official guide/check script."""
    p = APP / "kuavo_deploy/eval.py"
    s = p.read_text(encoding="utf-8")
    menu_old = '''        ("dagger", "DAgger任务: 沿用 dev 推理流程，支持 VR 人工接管与数据采集"),
        ("auto_test", "自动测试任务：仿真中自动测试模型，执行 eval_episodes 次"),'''
    menu_new = '''        ("auto_test", "自动测试任务：仿真中自动测试模型，执行 eval_episodes 次"),
        ("dagger", "DAgger任务: 沿用 dev 推理流程，支持 VR 人工接管与数据采集"),'''
    if menu_old in s:
        s = s.replace(menu_old, menu_new)
    # Only swap when the old mapping (3=dagger, 4=auto_test) is still present.
    if 'elif sub_choice == "3":\n            print("\\n是否录制 rosbag？' in s:
        s = s.replace('elif sub_choice == "3":', 'elif sub_choice == "__DAGGER__":')
        s = s.replace('elif sub_choice == "4":', 'elif sub_choice == "3":')
        s = s.replace('elif sub_choice == "__DAGGER__":', 'elif sub_choice == "4":')
    p.write_text(s, encoding="utf-8")


if __name__ == "__main__":
    patch_script_auto_test()
    patch_eval_menu()
    print("runtime patches applied")

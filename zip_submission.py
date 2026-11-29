import os
import shutil


# The handout says not to turn in models, so model weights are left out of the
# zip (they stay in the repo). The rest is clutter: caches, git/macOS files, and
# the temporary HTML that writeup/build_pdf.py writes while it runs.
SKIP = shutil.ignore_patterns(
    "*.pth", "*.pth.tar", "__pycache__", ".DS_Store", ".gitignore",
    "_report_build.html",
)


def copy_directory(src, dest):
    try:
        shutil.copytree(src, dest, ignore=SKIP)
    except shutil.Error as e:
        print("Directory not copied. Error: %s" % e)
    except OSError as e:
        print("Directory not copied. Error: %s" % e)


shutil.rmtree("temp_submission", ignore_errors=True)
os.mkdir("temp_submission")
for dir_name in ["code", "writeup", "results"]:
    copy_directory(dir_name, "/".join(["temp_submission", dir_name]))
shutil.make_archive("submission", "zip", "temp_submission")
shutil.rmtree("temp_submission", ignore_errors=True)

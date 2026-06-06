# Converts the video to mp3
import os
import subprocess

files = os.listdir("Videos")
for file in files:
    tutorial_number = file.split(".")[0]
    file_name = file.split(".")[1]
    print(tutorial_number,file_name)
    subprocess.run(["ffmpeg","-i",f"Videos/{file}",f"audios/{tutorial_number}_{file_name}.mp3"])
    # print(file)

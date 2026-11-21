from pathlib import Path
import json

TOPDIR = Path(__file__).parent.parent.parent.parent

def get_chip_config(chip_name):

    config = {"chip_name": chip_name, 
              "target": chip_name}
    
    if chip_name == 'default':
        config["target"] = "SL2610"

    for root_dir in [TOPDIR / 'tests' / 'testdata' / 'chips', TOPDIR / 'extras' / 'chips']:

        config_file = root_dir / f'{chip_name}.json'

        if not config_file.exists():
            continue

        with open(config_file, 'r') as f:
            file_config = json.load(f)
            config.update(file_config)

    return config
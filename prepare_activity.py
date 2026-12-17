"""Pin the CMU typing benchmark and eight real AWS CPU series from NAB."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

FOLDER = Path(__file__).resolve().parent / "data" / "activity_raw"
NAB = "https://raw.githubusercontent.com/numenta/NAB/master/"
CMU = "DSL-StrongPasswordData.csv"
WINDOWS = "combined_windows.json"
SERIES = {
    "ec2_cpu_utilization_24ae8d.csv": "ab446fbd8b9f37507eb2fdb06315826d8daeef02e241133ce06e0ee571ba53d9",
    "ec2_cpu_utilization_53ea38.csv": "8942e498de7b40f1b4a6d802755592c09b8fb73ce8f658763a09cb9ea1ea94ac",
    "ec2_cpu_utilization_5f5533.csv": "01613e6f632d067f11a5dfd40a188b0789752b388d9bc77a398bd06333878a76",
    "ec2_cpu_utilization_77c1ca.csv": "90ceabd570b449241ee24ff8a116a793979b7671ce4490707311bfea0e0aae1f",
    "ec2_cpu_utilization_825cc2.csv": "d768419037c9db269343822957314f57ee21a7d9a4d41df2add0d1ba45ba84de",
    "ec2_cpu_utilization_ac20cd.csv": "749a15c2e1a4543c21fee9cbf3338cd8a7ed5f5f8a1308b9b099b06c2c66e66b",
    "ec2_cpu_utilization_c6585a.csv": "d936cea74682ed43ac96b778352d7de294c0b0c168f4a7e6817162346cdb28c1",
    "ec2_cpu_utilization_fe7f93.csv": "f3433f8171f4dcea86c0c7af9996d0f166f812fa0f4567f1d5cd85d2d2cd69b4",
}
CPU_EXTRA = {
    "realAWSCloudwatch/rds_cpu_utilization_e47b3b.csv": "6b712b922ab3b3404c5a629d64a570c390c99471ee8b9b0ff7665f553fda92c1",
    "realAWSCloudwatch/rds_cpu_utilization_cc0c53.csv": "d5df979ef85928769a016cd0f935919d8c2a113926e21e1eb3a5001d688760e2",
    "realKnownCause/cpu_utilization_asg_misconfiguration.csv": "58ba65dc0737cfbac11b51514476d50c438d44011232144bb8d93f392df58f9f",
}
HASHES = {
    CMU: "b11d23538b1865fa6ecf4e8b78567caa312e9c1027604bb022fcc6ad7eaa7a33",
    WINDOWS: "1e1fbc4601321aad8d0f8b3784c8134299379f68f6c1f7777565f8ffd57ab6b1",
    **SERIES,
}


def check(name, data):
    expected = CPU_EXTRA[name] if name in CPU_EXTRA else HASHES[name]
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected content in {name}. Check source before using.")


def prepare(cpu_only=False):
    FOLDER.mkdir(exist_ok=True, parents=True)
    urls = {CMU: "https://www.cs.cmu.edu/~keystroke/" + CMU,
            WINDOWS: NAB + "labels/" + WINDOWS,
            **{name: NAB + "data/realAWSCloudwatch/" + name for name in SERIES}}
    if cpu_only:
        urls.pop(CMU)
        urls.update({key: NAB + "data/" + key for key in CPU_EXTRA})
    for name, url in urls.items():
        path = FOLDER / Path(name).name
        if path.exists():
            check(name, path.read_bytes())
        else:
            with urlopen(url, timeout=90) as response:
                data = response.read(12_000_000)
            check(name, data)
            with path.open("xb") as stream:
                stream.write(data)
        print("Verified", name, flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-only", action="store_true", help="Fetch all 11 CPU series and labels only")
    prepare(parser.parse_args().cpu_only)

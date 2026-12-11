''' nPrint-style encoding of a pcapML file (IPv4 header + UDP header + first payload bytes).

Re-implements the part of nPrint (Holland et al., CCS '21) that the paper used for the
Snowflake case study (`nprint -4 -u -p 10`):
    - every header bit becomes one column with value 0 or 1,
    - bits of a missing header (or of a missing part of it) are -1.

Main function: load_pcapml(path, n_packets, payload_bytes, direction) -> (X, y)
'''

import logging

import numpy as np
import pandas as pd
from scapy.layers.inet import IP, UDP
from scapy.layers.inet6 import IPv6
from scapy.layers.l2 import Ether
from scapy.utils import PcapNgReader

# scapy prints a warning for every pcapng comment, hide it
logging.getLogger("scapy.runtime").setLevel(logging.ERROR)


# header layout

# (field name, width in bits), in the order the fields appear in the header
IPV4_FIELDS = [
    ("ver", 4),
    ("hl", 4),
    ("tos", 8),
    ("tl", 16),
    ("id", 16),
    ("rbit", 1),
    ("dfbit", 1),
    ("mfbit", 1),
    ("foff", 13),
    ("ttl", 8),
    ("proto", 8),
    ("cksum", 16),
    ("src", 32),
    ("dst", 32),
    ("opt", 320),  # options: up to 40 bytes
]

UDP_FIELDS = [
    ("sport", 16),
    ("dport", 16),
    ("len", 16),
    ("cksum", 16),
]

IPV4_MAX_HEADER_BYTES = 60  # 20 bytes of fixed header + 40 bytes of options
UDP_HEADER_BYTES = 8

# DTLS constants (used to find the ClientHello)
DTLS_RECORD_HEADER_BYTES = 13
DTLS_CONTENT_TYPE_HANDSHAKE = 22
DTLS_HANDSHAKE_TYPE_CLIENT_HELLO = 1


# column names

def field_names(prefix : str, fields : list[tuple[str, int]]) -> list[str]:
    ''' Column name for every bit of every field, e.g. ipv4_ttl_0, ipv4_ttl_1, ..., ipv4_ttl_7. '''
    names = []

    for field_name, width in fields:
        for bit_index in range(width):
            names.append(f"{prefix}_{field_name}_{bit_index}")

    return names


def packet_columns(payload_bytes : int) -> list[str]:
    ''' Column names of one packet: IPv4 bits, then UDP bits, then payload bits. '''
    ipv4_columns = field_names("ipv4", IPV4_FIELDS)
    udp_columns = field_names("udp", UDP_FIELDS)

    payload_columns = []
    for bit_index in range(payload_bytes * 8):
        payload_columns.append(f"payload_bit_{bit_index}")

    return ipv4_columns + udp_columns + payload_columns


# encoding of one packet

def bytes_to_bits(data : bytes, n_bytes : int) -> np.ndarray:
    ''' Turns the first n_bytes of data into n_bytes * 8 bits.
        If data is shorter than n_bytes, the missing bits are -1. '''
    bits = np.full(n_bytes * 8, -1, dtype=np.int8)

    data = data[:n_bytes]
    data_as_numbers = np.frombuffer(data, dtype=np.uint8)  # every byte -> number 0..255
    data_bits = np.unpackbits(data_as_numbers)             # every number -> 8 bits, highest bit first

    bits[:len(data_bits)] = data_bits
    return bits


def encode_packet(frame : Ether, payload_bytes : int) -> np.ndarray:
    ''' nPrint vector of one packet: IPv4 header (padded to 60 bytes) + UDP header + payload. '''
    ip_header = b""
    udp_header = b""
    udp_payload = b""

    if IP in frame:
        ip_header_length = frame[IP].ihl * 4  # ihl is the header length in 4-byte words
        ip_header = bytes(frame[IP])[:ip_header_length]

    if UDP in frame:
        udp_header = bytes(frame[UDP])[:UDP_HEADER_BYTES]
        udp_payload = bytes(frame[UDP].payload)

    ip_bits = bytes_to_bits(ip_header, IPV4_MAX_HEADER_BYTES)
    udp_bits = bytes_to_bits(udp_header, UDP_HEADER_BYTES)
    payload_bits = bytes_to_bits(udp_payload, payload_bytes)

    return np.concatenate([ip_bits, udp_bits, payload_bits])


# information used to compute the direction

def get_addresses(frame : Ether) -> tuple[str, str]:
    ''' (source, destination) of a packet: IPv4 or IPv6 address, MAC address if there is no IP. '''
    if IP in frame:
        return frame[IP].src, frame[IP].dst

    if IPv6 in frame:
        return frame[IPv6].src, frame[IPv6].dst

    return frame.src, frame.dst


def is_client_hello(frame : Ether) -> bool:
    ''' True if the packet is a DTLS ClientHello.

        UDP payload of a DTLS handshake packet:
            byte 0          content type        (22 = handshake)
            bytes 1 - 12    rest of the record header (version, epoch, sequence number, length)
            byte 13         handshake type      (1 = ClientHello) '''
    if UDP not in frame:
        return False

    payload = bytes(frame[UDP].payload)

    if len(payload) <= DTLS_RECORD_HEADER_BYTES:
        return False

    content_type = payload[0]
    handshake_type = payload[DTLS_RECORD_HEADER_BYTES]

    return (content_type == DTLS_CONTENT_TYPE_HANDSHAKE
            and handshake_type == DTLS_HANDSHAKE_TYPE_CLIENT_HELLO)


def get_directions_by_ip(addresses : list[tuple[str, str]], first_client_hello : int) -> list[int]:
    ''' Fallback of get_directions, used when no MAC address is in every packet.

        The server is the destination of the first ClientHello. We look for the server and not
        for the client, because the client can send from several addresses (WebRTC tries several
        address pairs at once), while the server is one address. '''
    _, server = addresses[first_client_hello]

    directions = []
    for source, _ in addresses:
        if source == server:
            directions.append(0)
        else:
            directions.append(1)

    return directions


def get_directions(addresses : list[tuple[str, str]], macs : list[tuple[str, str]],
                   client_hellos : list[bool]) -> list[int]:
    ''' Direction of every packet of one sample: 1 = sent from the DTLS client side, 0 = from the server side.

        The client side is the side that sent the first ClientHello
        (if the sample has no ClientHello: the side that sent the first packet).

        The sides are found by MAC address. The capture machine sends or receives every packet,
        so its MAC address is in every packet, as source or destination. MAC addresses in every packet:
            1       it is the capture machine (the other side changed, e.g. router -> direct LAN connection)
            2       every packet goes between the same two machines, either of them can be used
            0       the capture machine changed its MAC (e.g. Wi-Fi -> Ethernet), we use IP addresses instead
        A packet is from the client side if it is sent by the capture machine exactly when
        the first ClientHello is.

        We use MAC and not IP addresses because WebRTC can switch from IPv4 to IPv6 in the middle
        of a handshake: the IP addresses of both sides change, the MAC addresses do not. '''
    if True in client_hellos:
        first_client_hello = client_hellos.index(True)
    else:
        first_client_hello = 0

    # MAC addresses that are in every packet
    common_macs = set(macs[0])
    for source_mac, destination_mac in macs:
        common_macs = common_macs & {source_mac, destination_mac}

    if len(common_macs) == 0:
        return get_directions_by_ip(addresses, first_client_hello)

    # with 2 common MACs this can also be the other machine: the directions come out the same.
    # sorted() only makes the choice the same in every run
    capture_mac = sorted(common_macs)[0]

    first_client_hello_source, _ = macs[first_client_hello]
    client_is_capture_machine = first_client_hello_source == capture_mac

    directions = []
    for source_mac, _ in macs:
        sent_by_capture_machine = source_mac == capture_mac
        if sent_by_capture_machine == client_is_capture_machine:
            directions.append(1)
        else:
            directions.append(0)

    return directions


# reading the file

def read_samples(path : str, payload_bytes : int) -> dict[str, dict]:
    ''' Reads a pcapML file and groups its packets into samples.

        In pcapML every packet has a comment "sampleID,label". All packets with the same sampleID
        form one sample (here: one DTLS handshake). Returns
            {sample_id: {"label": str,
                         "packets": [nPrint vector of every packet],
                         "addresses": [(source, destination) IP address of every packet],
                         "macs": [(source, destination) MAC address of every packet],
                         "client_hellos": [is every packet a ClientHello]}}
        The lists are in file order, and element i of every list belongs to packet i. '''
    samples = {}

    # "with" closes the file at the end, otherwise it stays locked on Windows
    with PcapNgReader(path) as reader:
        for packet in reader:
            comment = packet.comment.decode()
            sample_id, label = comment.split(",", 1)

            # scapy does not detect the link type of this file, so we parse it as Ethernet ourselves
            frame = Ether(bytes(packet))

            if sample_id not in samples:
                samples[sample_id] = {
                    "label": label,
                    "packets": [],
                    "addresses": [],
                    "macs": [],
                    "client_hellos": [],
                }

            sample = samples[sample_id]
            sample["packets"].append(encode_packet(frame, payload_bytes))
            sample["addresses"].append(get_addresses(frame))
            sample["macs"].append((frame.src, frame.dst))
            sample["client_hellos"].append(is_client_hello(frame))

    return samples


def load_pcapml(path : str, n_packets : int | None, payload_bytes : int,
                direction : bool = True) -> tuple[pd.DataFrame, pd.Series]:
    ''' Reads a pcapML file and returns (X, y): one row per sample.

        A row is the packets of the sample, one after another. Column names are
        pkt{packet index}_{field}_{bit}, e.g. pkt1_udp_len_9.
        n_packets = None   keep all packets, shorter samples are padded to the longest one (like nPrintML)
        n_packets = k      keep only the first k packets
        Missing packets are filled with -1.

        With direction = True every packet gets one more column pkt{j}_dir (see get_directions).
        It is computed from the MAC addresses (IP addresses as a fallback), so the address columns
        can be dropped later without losing the direction. '''
    samples = read_samples(path, payload_bytes)

    if n_packets is None:
        n_packets = max(len(sample["packets"]) for sample in samples.values())

    # columns of one packet
    columns_per_packet = packet_columns(payload_bytes)
    if direction:
        columns_per_packet.append("dir")

    empty_packet = np.full(len(columns_per_packet), -1, dtype=np.int8)

    # one row per sample
    rows = []
    sample_ids = []
    labels = []

    for sample_id, sample in samples.items():
        packets = sample["packets"]

        # direction is computed on all packets, before cutting to n_packets
        if direction:
            directions = get_directions(sample["addresses"], sample["macs"], sample["client_hellos"])

            packets_with_direction = []
            for packet_bits, packet_direction in zip(packets, directions):
                packets_with_direction.append(np.append(packet_bits, np.int8(packet_direction)))
            packets = packets_with_direction

        packets = packets[:n_packets]
        while len(packets) < n_packets:
            packets.append(empty_packet)

        rows.append(np.concatenate(packets))
        sample_ids.append(sample_id)
        labels.append(sample["label"])

    # column names of the whole row: pkt0_..., pkt1_..., ...
    column_names = []
    for packet_index in range(n_packets):
        for column in columns_per_packet:
            column_names.append(f"pkt{packet_index}_{column}")

    X = pd.DataFrame(np.vstack(rows), index=sample_ids, columns=column_names)
    y = pd.Series(labels, index=sample_ids, name="label")

    assert len(X) == len(y)
    return X, y


# reading the table back

def column_fields(columns : pd.Index) -> pd.Index:
    ''' Field of every column: pkt3_ipv4_ttl_5 -> ipv4_ttl, pkt3_payload_bit_17 -> payload_bit, pkt3_dir -> dir. '''
    without_packet = columns.str.replace(r"^pkt\d+_", "", regex=True)
    without_bit = without_packet.str.replace(r"_\d+$", "", regex=True)
    return without_bit


def column_packets(columns : pd.Index) -> np.ndarray:
    ''' Packet index of every column: pkt3_ipv4_ttl_5 -> 3. '''
    packet_numbers = columns.str.extract(r"^pkt(\d+)_")[0]
    return packet_numbers.astype(int).to_numpy()


def field_value(X : pd.DataFrame, packet_index : int, field : str, width : int,
                first_bit : int = 0) -> pd.Series:
    ''' Integer value of one field of one packet, rebuilt from its bit columns.
        Example: field_value(X, 1, "udp_len", 16) -> UDP length of the second packet of every sample.
        For payload bytes use field="payload_bit": byte 2 is field_value(X, j, "payload_bit", 8, first_bit=16).
        -1 if the sample has no packet at this position.
        X must still contain all bit columns of the field (use the table before constant columns are dropped). '''
    bit_columns = []
    for bit_index in range(first_bit, first_bit + width):
        bit_columns.append(f"pkt{packet_index}_{field}_{bit_index}")

    bits = X[bit_columns].to_numpy().astype(np.int64)

    values = np.zeros(len(X), dtype=np.int64)
    for bit_position in range(width):
        bit = np.clip(bits[:, bit_position], 0, 1)  # -1 counts as 0 here, fixed below
        values = values * 2 + bit

    packet_missing = (bits == -1).any(axis=1)
    values[packet_missing] = -1

    return pd.Series(values, index=X.index, name=f"pkt{packet_index}_{field}")


# feature importance

def importance_table(columns : list[str], importances : list[float]) -> pd.DataFrame:
    ''' Table with one row per column of X: its importance, packet index, bit and field.
        Example: pkt3_udp_len_9 -> packet 3, bit udp_len_9, field udp_len. '''
    table = pd.DataFrame({"column": columns, "importance": importances})

    # "pkt3_udp_len_9" -> packet "3", bit "udp_len_9"
    parts = table["column"].str.extract(r"^pkt(?P<packet>\d+)_(?P<bit>.+)$")
    table["packet"] = parts["packet"].astype(int)
    table["bit"] = parts["bit"]

    # "udp_len_9" -> "udp_len",  "payload_bit_17" -> "payload"
    field = table["bit"].str.replace(r"_\d+$", "", regex=True)
    table["field"] = field.str.replace("payload_bit", "payload")

    return table

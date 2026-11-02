"""
Modbus RTU communication protocol for the Inspire Hand.
"""

import serial
import threading
import time
from enum import IntEnum
from typing import Dict, List, Optional
from .exceptions import ConnectionError, CommandError


class ModbusFunction(IntEnum):
    """Modbus function codes"""
    READ_HOLDING_REGISTERS = 0x03
    WRITE_SINGLE_REGISTER = 0x06
    WRITE_MULTIPLE_REGISTERS = 0x10


# One lock per serial port, shared by every ModbusClient that talks to that
# port.  A Modbus RTU transaction (request + response) must never interleave
# with another transaction on the same bus, and this code base creates several
# InspireHand objects for the same /dev/ttyUSBx (HandController in
# arm_control_3, the cached controllers in hand_actions, ...).  Locking per
# port rather than per instance is what lets the background force monitor
# poll while finger commands are being sent.
_PORT_LOCKS: Dict[str, threading.RLock] = {}
_PORT_LOCKS_GUARD = threading.Lock()


def get_port_lock(port: str) -> threading.RLock:
    """Return the lock that serialises all Modbus transactions on ``port``."""
    with _PORT_LOCKS_GUARD:
        lock = _PORT_LOCKS.get(port)
        if lock is None:
            lock = threading.RLock()
            _PORT_LOCKS[port] = lock
        return lock


class ModbusClient:
    """Low-level Modbus RTU client for communication with the Inspire Hand."""

    # Fixed delay the write functions wait before reading the response.  The
    # tuned hand/arm choreographies implicitly depend on each write taking this
    # long, so it is deliberately left unchanged.  Reads instead wait only for
    # the expected number of bytes (bounded by ``response_timeout``) and
    # complete in a few milliseconds, which keeps the port free for commands
    # while the force monitor is polling.
    WRITE_RESPONSE_DELAY = 0.2

    def __init__(self, port: str = '/dev/ttyUSB0', baudrate: int = 115200, slave_id: int = 1,
                 response_timeout: float = 0.2):
        """
        Initialize the Modbus RTU client.

        Args:
            port: Serial port path
            baudrate: Serial baudrate
            slave_id: Modbus slave ID of the device
            response_timeout: Maximum time to wait for a read response (seconds)
        """
        self.port = port
        self.baudrate = baudrate
        self.slave_id = slave_id
        self.response_timeout = response_timeout
        self.ser = None
        self.debug = False
        self.lock = get_port_lock(port)

    def connect(self) -> bool:
        """
        Connect to the device.

        Returns:
            True if connection successful, False otherwise

        Raises:
            ConnectionError: If there's an issue connecting to the device
        """
        try:
            self.ser = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
                timeout=self.response_timeout
            )

            if self.ser.is_open:
                if self.debug:
                    print(f"Connected to device on {self.port}")
                return True
            return False
        except Exception as e:
            raise ConnectionError(f"Failed to connect: {e}")

    def disconnect(self) -> None:
        """Disconnect from the device."""
        if self.ser and self.ser.is_open:
            self.ser.close()
            if self.debug:
                print("Disconnected from device")

    def _calculate_crc(self, data: bytearray) -> bytes:
        """
        Calculate Modbus CRC16.

        Args:
            data: Data to calculate CRC for

        Returns:
            CRC as bytes (little-endian)
        """
        crc = 0xFFFF
        for byte in data:
            crc ^= byte
            for _ in range(8):
                if crc & 0x0001:
                    crc = (crc >> 1) ^ 0xA001
                else:
                    crc = crc >> 1
        return crc.to_bytes(2, byteorder='little')

    def _flush_input(self) -> None:
        """Drop bytes left over from an earlier (e.g. timed out) transaction."""
        reset = getattr(self.ser, "reset_input_buffer", None)
        if reset is not None:
            try:
                reset()
            except Exception:
                pass

    def _read_exact(self, n: int) -> bytes:
        """Read up to ``n`` bytes, giving up after ``response_timeout`` seconds."""
        buf = bytearray()
        deadline = time.monotonic() + self.response_timeout
        while len(buf) < n:
            chunk = self.ser.read(n - len(buf))
            if chunk:
                buf.extend(chunk)
            elif time.monotonic() >= deadline:
                break
        return bytes(buf)

    def _read_response(self, function: int, expected_len: int) -> bytes:
        """
        Read one Modbus RTU response frame for ``function``.

        Handles the 5-byte exception frame (function | 0x80) and verifies the
        CRC.  Raises CommandError on timeout or malformed data.
        """
        header = self._read_exact(3)  # slave id, function, byte count / exception code
        if not header:
            raise CommandError("No response received")
        if len(header) < 3:
            raise CommandError("Incomplete response")
        if header[0] != self.slave_id:
            raise CommandError(f"Invalid response (slave id {header[0]})")
        if header[1] == (function | 0x80):
            self._read_exact(2)  # consume CRC of the exception frame
            raise CommandError(
                f"Modbus exception 0x{header[2]:02X} for function 0x{function:02X}")
        if header[1] != function:
            raise CommandError(f"Invalid response (function 0x{header[1]:02X})")

        rest = self._read_exact(expected_len - len(header))
        response = bytes(header) + rest
        if self.debug:
            print(f"Response: {' '.join([f'0x{b:02X}' for b in response])}")
        if len(response) < expected_len:
            raise CommandError("Incomplete response")
        if self._calculate_crc(bytearray(response[:-2])) != response[-2:]:
            raise CommandError("CRC mismatch in response")
        return response

    def read_holding_registers(self, address: int, num_registers: int = 1) -> Optional[List[int]]:
        """
        Read holding registers (Modbus function 0x03).

        Args:
            address: Starting register address
            num_registers: Number of registers to read

        Returns:
            List of register values

        Raises:
            ConnectionError: If not connected to device
            CommandError: If command fails
        """
        if not self.ser or not self.ser.is_open:
            raise ConnectionError("Not connected to device")

        # Create Modbus RTU frame for reading registers
        packet = bytearray([
            self.slave_id,                  # Slave ID
            ModbusFunction.READ_HOLDING_REGISTERS,  # Function code
            (address >> 8) & 0xFF,          # Address high byte
            address & 0xFF,                 # Address low byte
            (num_registers >> 8) & 0xFF,    # Number of registers high byte
            num_registers & 0xFF            # Number of registers low byte
        ])

        # Add CRC
        packet.extend(self._calculate_crc(packet))

        # slave id + function + byte count + data + CRC
        expected_len = 3 + 2 * num_registers + 2

        with self.lock:
            if self.debug:
                print(f"Sending read request: {' '.join([f'0x{b:02X}' for b in packet])}")
            try:
                self._flush_input()
                self.ser.write(packet)
                response = self._read_response(ModbusFunction.READ_HOLDING_REGISTERS, expected_len)
            except CommandError:
                raise
            except Exception as e:
                raise CommandError(f"Error reading registers: {e}")

        byte_count = response[2]
        if byte_count != 2 * num_registers:
            raise CommandError(f"Invalid response (byte count {byte_count})")
        return [(response[3 + i] << 8) | response[4 + i] for i in range(0, byte_count, 2)]

    def write_single_register(self, address: int, value: int) -> bool:
        """
        Write to a single holding register (Modbus function 0x06).

        Args:
            address: Register address
            value: Value to write (0-65535)

        Returns:
            True if successful

        Raises:
            ConnectionError: If not connected to device
            CommandError: If command fails
        """
        if not self.ser or not self.ser.is_open:
            raise ConnectionError("Not connected to device")

        # Create Modbus RTU frame for writing a register
        packet = bytearray([
            self.slave_id,                  # Slave ID
            ModbusFunction.WRITE_SINGLE_REGISTER,  # Function code
            (address >> 8) & 0xFF,          # Address high byte
            address & 0xFF,                 # Address low byte
            (value >> 8) & 0xFF,            # Value high byte
            value & 0xFF                    # Value low byte
        ])

        # Add CRC
        packet.extend(self._calculate_crc(packet))

        with self.lock:
            if self.debug:
                print(f"Sending write request: {' '.join([f'0x{b:02X}' for b in packet])}")

            try:
                self._flush_input()
                self.ser.write(packet)
                time.sleep(self.WRITE_RESPONSE_DELAY)  # Wait for response

                # Check for response
                if self.ser.in_waiting:
                    response = self.ser.read(self.ser.in_waiting)
                    if self.debug:
                        print(f"Response: {' '.join([f'0x{b:02X}' for b in response])}")

                    # Check if response is valid
                    if len(response) >= 8 and response[0] == self.slave_id and response[1] == ModbusFunction.WRITE_SINGLE_REGISTER:
                        return True
                    else:
                        raise CommandError("Invalid response")
                else:
                    raise CommandError("No response received")
            except Exception as e:
                raise CommandError(f"Error writing register: {e}")

    def write_multiple_registers(self, address: int, values: List[int]) -> bool:
        """
        Write to multiple holding registers (Modbus function 0x10).

        Args:
            address: Starting register address
            values: List of values to write

        Returns:
            True if successful

        Raises:
            ConnectionError: If not connected to device
            CommandError: If command fails
        """
        if not self.ser or not self.ser.is_open:
            raise ConnectionError("Not connected to device")

        # Create Modbus RTU frame for writing multiple registers
        num_registers = len(values)
        byte_count = num_registers * 2

        packet = bytearray([
            self.slave_id,                  # Slave ID
            ModbusFunction.WRITE_MULTIPLE_REGISTERS,  # Function code
            (address >> 8) & 0xFF,          # Address high byte
            address & 0xFF,                 # Address low byte
            (num_registers >> 8) & 0xFF,    # Number of registers high byte
            num_registers & 0xFF,           # Number of registers low byte
            byte_count                      # Byte count
        ])

        # Add data values
        for value in values:
            packet.append((value >> 8) & 0xFF)  # Value high byte
            packet.append(value & 0xFF)         # Value low byte

        # Add CRC
        packet.extend(self._calculate_crc(packet))

        with self.lock:
            if self.debug:
                print(f"Sending write multiple request: {' '.join([f'0x{b:02X}' for b in packet])}")

            try:
                self._flush_input()
                self.ser.write(packet)
                time.sleep(self.WRITE_RESPONSE_DELAY)  # Wait for response

                # Check for response
                if self.ser.in_waiting:
                    response = self.ser.read(self.ser.in_waiting)
                    if self.debug:
                        print(f"Response: {' '.join([f'0x{b:02X}' for b in response])}")

                    # Check if response is valid
                    if len(response) >= 8 and response[0] == self.slave_id and response[1] == ModbusFunction.WRITE_MULTIPLE_REGISTERS:
                        return True
                    else:
                        raise CommandError("Invalid response")
                else:
                    raise CommandError("No response received")
            except Exception as e:
                raise CommandError(f"Error writing registers: {e}")

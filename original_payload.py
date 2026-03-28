import socket
import json

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("0.0.0.0", 5005))
print("Listening on port 5005...")
print("Waiting for payload...\n")

while True:
    try:
        data, addr = sock.recvfrom(65535)
        payload = json.loads(data.decode('utf-8'))
        
        # Print full payload beautifully
        print("="*50)
        print(f"From: {addr}")
        print("="*50)
        print(json.dumps(payload, indent=2))
        print("="*50)
        print()
        
    except Exception as e:
        print(f"Error: {e}")
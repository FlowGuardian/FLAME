"""CnC服务器检测模块.

检测命令和控制（Command and Control）服务器是否处于活动状态。
"""

import socket
import requests
import dns.resolver
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime
import logging
import time

logger = logging.getLogger(__name__)


@dataclass
class CNCServerInfo:
    """CnC服务器信息."""
    server_address: str
    server_port: Optional[int]
    protocol: str  # 'http', 'https', 'tcp', 'udp', 'dns'
    is_active: bool
    response_time: float
    detection_time: str
    metadata: Dict = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class CNCDetector:
    """CnC服务器检测器.
    
    通过分析网络活动来检查命令和控制服务器是否处于活动状态。
    """

    def __init__(
        self,
        timeout: int = 5,
        check_dns: bool = True,
        check_http: bool = True,
        check_tcp: bool = True,
    ):
        """
        Args:
            timeout: 连接超时时间（秒）
            check_dns: 是否检查DNS解析
            check_http: 是否检查HTTP/HTTPS连接
            check_tcp: 是否检查TCP连接
        """
        self.timeout = timeout
        self.check_dns = check_dns
        self.check_http = check_http
        self.check_tcp = check_tcp

    def check_dns_resolution(self, domain: str) -> Tuple[bool, List[str]]:
        """
        检查DNS解析.
        
        Args:
            domain: 域名
            
        Returns:
            (is_resolved, ip_addresses): DNS是否解析成功，IP地址列表
        """
        try:
            answers = dns.resolver.resolve(domain, "A")
            ip_addresses = [str(answer) for answer in answers]
            return True, ip_addresses
        except Exception as e:
            logger.debug(f"DNS解析失败 {domain}: {e}")
            return False, []

    def check_tcp_connection(
        self,
        host: str,
        port: int,
    ) -> Tuple[bool, float]:
        """
        检查TCP连接.
        
        Args:
            host: 主机地址
            port: 端口号
            
        Returns:
            (is_connected, response_time): 是否连接成功，响应时间（秒）
        """
        start_time = time.time()
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(self.timeout)
            result = sock.connect_ex((host, port))
            sock.close()
            response_time = time.time() - start_time
            
            is_connected = result == 0
            return is_connected, response_time
        except Exception as e:
            logger.debug(f"TCP连接检查失败 {host}:{port}: {e}")
            return False, time.time() - start_time

    def check_http_connection(
        self,
        url: str,
    ) -> Tuple[bool, float, Optional[Dict]]:
        """
        检查HTTP/HTTPS连接.
        
        Args:
            url: URL地址
            
        Returns:
            (is_active, response_time, response_info): 是否活动，响应时间，响应信息
        """
        start_time = time.time()
        try:
            response = requests.get(
                url,
                timeout=self.timeout,
                allow_redirects=True,
                verify=False,  # 忽略SSL证书验证（用于检测恶意服务器）
            )
            response_time = time.time() - start_time
            
            response_info = {
                "status_code": response.status_code,
                "headers": dict(response.headers),
                "content_length": len(response.content),
            }
            
            is_active = response.status_code < 500
            return is_active, response_time, response_info
        except Exception as e:
            logger.debug(f"HTTP连接检查失败 {url}: {e}")
            return False, time.time() - start_time, None

    def detect_cnc_server(
        self,
        server_address: str,
        port: Optional[int] = None,
        protocol: Optional[str] = None,
    ) -> CNCServerInfo:
        """
        检测CnC服务器活动状态.
        
        Args:
            server_address: 服务器地址（域名或IP）
            port: 端口号（如果为None，根据协议使用默认端口）
            protocol: 协议类型（'http', 'https', 'tcp', 'dns'）
            
        Returns:
            cnc_info: CnC服务器信息
        """
        # 自动检测协议
        if protocol is None:
            if server_address.startswith("http://"):
                protocol = "http"
                server_address = server_address.replace("http://", "")
            elif server_address.startswith("https://"):
                protocol = "https"
                server_address = server_address.replace("https://", "")
            else:
                # 尝试检测
                if ":" in server_address:
                    server_address, port_str = server_address.rsplit(":", 1)
                    port = int(port_str)
                protocol = "tcp" if port else "dns"
        
        # 设置默认端口
        if port is None:
            if protocol == "http":
                port = 80
            elif protocol == "https":
                port = 443
            elif protocol == "tcp":
                port = 80
        
        is_active = False
        response_time = 0.0
        metadata = {}
        
        # DNS检查
        if self.check_dns and "." in server_address:
            dns_resolved, ip_addresses = self.check_dns_resolution(server_address)
            metadata["dns_resolved"] = dns_resolved
            metadata["ip_addresses"] = ip_addresses
            
            if not dns_resolved:
                # DNS解析失败，服务器可能不活动
                is_active = False
            else:
                # 使用第一个IP地址进行后续检查
                if ip_addresses:
                    server_address = ip_addresses[0]
        
        # HTTP/HTTPS检查
        if protocol in ["http", "https"] and self.check_http:
            url = f"{protocol}://{server_address}:{port}"
            http_active, http_time, http_info = self.check_http_connection(url)
            is_active = http_active
            response_time = http_time
            metadata.update(http_info or {})
        
        # TCP检查
        elif protocol == "tcp" and self.check_tcp:
            tcp_active, tcp_time = self.check_tcp_connection(server_address, port)
            is_active = tcp_active
            response_time = tcp_time
        
        # DNS检查（仅DNS协议）
        elif protocol == "dns" and self.check_dns:
            dns_resolved, ip_addresses = self.check_dns_resolution(server_address)
            is_active = dns_resolved
            response_time = 0.1  # DNS查询通常很快
            metadata["ip_addresses"] = ip_addresses
        
        return CNCServerInfo(
            server_address=server_address,
            server_port=port,
            protocol=protocol,
            is_active=is_active,
            response_time=response_time,
            detection_time=datetime.now().isoformat(),
            metadata=metadata,
        )

    def detect_multiple_servers(
        self,
        server_list: List[Dict[str, any]],
    ) -> List[CNCServerInfo]:
        """
        批量检测多个CnC服务器.
        
        Args:
            server_list: 服务器列表，每个元素包含 'address', 'port', 'protocol' 等字段
            
        Returns:
            cnc_info_list: CnC服务器信息列表
        """
        results = []
        
        for server_config in server_list:
            try:
                cnc_info = self.detect_cnc_server(
                    server_address=server_config.get("address"),
                    port=server_config.get("port"),
                    protocol=server_config.get("protocol"),
                )
                results.append(cnc_info)
            except Exception as e:
                logger.error(f"检测服务器失败 {server_config}: {e}")
        
        return results

    def monitor_network_activity(
        self,
        duration: int = 60,
        check_interval: int = 5,
    ) -> List[CNCServerInfo]:
        """
        监控网络活动（模拟实现）.
        
        注意：实际实现需要捕获网络流量或监控系统网络连接。
        
        Args:
            duration: 监控持续时间（秒）
            check_interval: 检查间隔（秒）
            
        Returns:
            detected_servers: 检测到的服务器列表
        """
        detected_servers = []
        start_time = time.time()
        
        logger.info(f"开始监控网络活动，持续 {duration} 秒")
        
        # 这里应该实现实际的网络流量捕获
        # 例如使用 scapy, pcap 等工具
        # 当前为占位实现
        
        while time.time() - start_time < duration:
            # 实际实现中，这里应该分析网络流量
            # 提取可疑的连接目标
            time.sleep(check_interval)
        
        logger.info(f"监控完成，检测到 {len(detected_servers)} 个可疑服务器")
        return detected_servers



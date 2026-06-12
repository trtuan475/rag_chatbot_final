# app/routers/shops.py
from fastapi import APIRouter, HTTPException, Depends, logger
from sqlalchemy import create_engine, Column, String, Integer, Float, ForeignKey, Text
from sqlalchemy.orm import sessionmaker, relationship, declarative_base, Session
from sqlalchemy.ext.automap import automap_base
from typing import List
import uuid
import os
import time
from sqlalchemy.exc import OperationalError
import json
from pathlib import Path
from app.models import ShopCreate, Shop, ProductCreate, Product

DATABASE_URL = os.getenv("DB_URL", "mysql+pymysql://root:12345@mysql_db:3306/rag_chatbot_db")

# Thử kết nối với retry
for attempt in range(10):
    try:
        engine = create_engine(DATABASE_URL, pool_pre_ping=True)
        conn = engine.connect()
        conn.close()
        break
    except OperationalError:
        time.sleep(3)
else:
    raise Exception("Cannot connect to MySQL after several attempts")

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Tạo Base riêng cho bảng mới (không ảnh hưởng bảng products có sẵn)
Base = declarative_base()

# --- SQLAlchemy Models cho chức năng quản lý shop ---
class ShopModel(Base):
    __tablename__ = "managed_shops"  # Đổi tên bảng để không xung đột
    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    name = Column(String(255), nullable=False)
    managed_products = relationship("ManagedProductModel", back_populates="shop", cascade="all, delete-orphan")

class ManagedProductModel(Base):
    __tablename__ = "managed_products"  # Đổi tên bảng
    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    name = Column(String(255), nullable=False)
    content = Column(Text)
    gender = Column(String(50))
    color = Column(String(50))
    season = Column(String(50))
    year = Column(Integer)
    article_type = Column(String(100))
    image_url = Column(String(500))
    price = Column(Float, default=0.0)
    shop_id = Column(String(36), ForeignKey("managed_shops.id"))
    shop = relationship("ShopModel", back_populates="managed_products")

# Tạo bảng mới
Base.metadata.create_all(bind=engine)

# Dependency
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

router = APIRouter(prefix="/api", tags=["shops"])

# --- Shop CRUD ---
@router.post("/shops", response_model=Shop)
def create_shop(shop: ShopCreate, db: Session = Depends(get_db)):
    db_shop = ShopModel(name=shop.name)
    db.add(db_shop)
    db.commit()
    db.refresh(db_shop)
    # Chuyển đổi sang response model
    return Shop(
        id=db_shop.id,
        name=db_shop.name,
        products=[]
    )

@router.get("/shops", response_model=List[Shop])
def list_shops(db: Session = Depends(get_db)):
    shops = db.query(ShopModel).all()
    result = []
    for shop in shops:
        products = []
        for p in shop.managed_products:
            products.append(Product(
                id=p.id,
                name=p.name,
                content=p.content,
                gender=p.gender,
                color=p.color,
                season=p.season,
                year=p.year,
                article_type=p.article_type,
                image_url=p.image_url,
                price=p.price,
                shop_id=p.shop_id
            ))
        result.append(Shop(
            id=shop.id,
            name=shop.name,
            products=products
        ))
    return result

@router.get("/shops/{shop_id}", response_model=Shop)
def get_shop(shop_id: str, db: Session = Depends(get_db)):
    shop = db.query(ShopModel).filter(ShopModel.id == shop_id).first()
    if not shop:
        raise HTTPException(status_code=404, detail="Shop not found")
    products = []
    for p in shop.managed_products:
        products.append(Product(
            id=p.id,
            name=p.name,
            content=p.content,
            gender=p.gender,
            color=p.color,
            season=p.season,
            year=p.year,
            article_type=p.article_type,
            image_url=p.image_url,
            price=p.price,
            shop_id=p.shop_id
        ))
    return Shop(
        id=shop.id,
        name=shop.name,
        products=products
    )

@router.delete("/shops/{shop_id}")
def delete_shop(shop_id: str, db: Session = Depends(get_db)):
    shop = db.query(ShopModel).filter(ShopModel.id == shop_id).first()
    if not shop:
        raise HTTPException(status_code=404, detail="Shop not found")
    db.delete(shop)
    db.commit()
    return {"ok": True}

# --- Product CRUD ---
@router.post("/shops/{shop_id}/products", response_model=Product)
def add_product(shop_id: str, product: ProductCreate, db: Session = Depends(get_db)):
    shop = db.query(ShopModel).filter(ShopModel.id == shop_id).first()
    if not shop:
        raise HTTPException(status_code=404, detail="Shop not found")
    db_product = ManagedProductModel(**product.dict(), shop_id=shop_id)
    db.add(db_product)
    db.commit()
    db.refresh(db_product)
    return Product(
        id=db_product.id,
        name=db_product.name,
        content=db_product.content,
        gender=db_product.gender,
        color=db_product.color,
        season=db_product.season,
        year=db_product.year,
        article_type=db_product.article_type,
        image_url=db_product.image_url,
        price=db_product.price,
        shop_id=db_product.shop_id
    )

@router.put("/products/{product_id}", response_model=Product)
def update_product(product_id: str, product: ProductCreate, db: Session = Depends(get_db)):
    db_product = db.query(ManagedProductModel).filter(ManagedProductModel.id == product_id).first()
    if not db_product:
        raise HTTPException(status_code=404, detail="Product not found")
    for key, value in product.dict().items():
        setattr(db_product, key, value)
    db.commit()
    db.refresh(db_product)
    return Product(
        id=db_product.id,
        name=db_product.name,
        content=db_product.content,
        gender=db_product.gender,
        color=db_product.color,
        season=db_product.season,
        year=db_product.year,
        article_type=db_product.article_type,
        image_url=db_product.image_url,
        price=db_product.price,
        shop_id=db_product.shop_id
    )

@router.delete("/products/{product_id}")
def delete_product(product_id: str, db: Session = Depends(get_db)):
    db_product = db.query(ManagedProductModel).filter(ManagedProductModel.id == product_id).first()
    if not db_product:
        raise HTTPException(status_code=404, detail="Product not found")
    db.delete(db_product)
    db.commit()
    return {"ok": True}
@router.post("/shops/{shop_id}/import-jsonl")
async def import_jsonl_to_shop(
    shop_id: str,
    file_path: str = None,  # optional: đường dẫn file JSONL
    db: Session = Depends(get_db)
):
    """
    Import sản phẩm từ file JSONL vào shop.
    Nếu không cung cấp file_path, sẽ dùng file mặc định trong Docker.
    """
    # Kiểm tra shop tồn tại
    shop = db.query(ShopModel).filter(ShopModel.id == shop_id).first()
    if not shop:
        raise HTTPException(status_code=404, detail="Shop not found")
    
    # Xác định đường dẫn file
    if not file_path:
        # Đường dẫn mặc định trong Docker container
        file_path = "/app/data/products_data_raw.jsonl"
    
    # Nếu chạy local, thử đường dẫn khác
    if not os.path.exists(file_path):
        file_path = "./data/products_data_raw.jsonl"
    
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail=f"JSONL file not found: {file_path}")
    
    imported_count = 0
    skipped_count = 0
    errors = []
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                try:
                    data = json.loads(line.strip())
                    
                    # Trích xuất thông tin từ JSONL
                    content = data.get("content", "")
                    metadata = data.get("metadata", {})
                    
                    # Parse tên sản phẩm từ content (ví dụ: "Name: Product Name.")
                    name = "Unknown Product"
                    if content.startswith("Name: "):
                        name_part = content.split(".")[0]  # Lấy phần trước dấu chấm đầu tiên
                        name = name_part.replace("Name: ", "").strip()
                    
                    # Tạo sản phẩm mới
                    product = ManagedProductModel(
                        id=str(uuid.uuid4()),
                        name=name,
                        content=content,
                        gender=metadata.get("gender", ""),
                        color=metadata.get("color", ""),
                        season=metadata.get("season", ""),
                        year=metadata.get("year", 0),
                        article_type=metadata.get("article_type", ""),
                        image_url=metadata.get("image_url", ""),
                        price=0.0,
                        shop_id=shop_id
                    )
                    
                    db.add(product)
                    imported_count += 1
                    
                    # Commit mỗi 50 sản phẩm để tránh quá tải
                    if imported_count % 50 == 0:
                        db.commit()
                        logger.info(f"Imported {imported_count} products so far...")
                        
                except json.JSONDecodeError as e:
                    errors.append(f"Line {line_num}: Invalid JSON - {str(e)}")
                    skipped_count += 1
                except Exception as e:
                    errors.append(f"Line {line_num}: {str(e)}")
                    skipped_count += 1
            
            # Commit phần còn lại
            db.commit()
            
        return {
            "status": "success",
            "message": f"Imported {imported_count} products to shop '{shop.name}'",
            "imported_count": imported_count,
            "skipped_count": skipped_count,
            "total_lines": line_num,
            "errors": errors[:10]  # Chỉ trả về 10 lỗi đầu tiên
        }
        
    except Exception as e:
        db.rollback()
        logger.error(f"Import failed: {e}")
        raise HTTPException(status_code=500, detail=f"Import failed: {str(e)}")

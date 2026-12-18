package bluerock

import (
	"context"
	"fmt"
	"log"
	"time"

	"github.com/cbaguilar/svwatergo/internal/database"
	"github.com/cbaguilar/svwatergo/internal/systemservice"
	"github.com/cbaguilar/svwatergo/internal/util"
)

//systemmanager.go

type BluerockManager struct {
	DB BluerockDatastore
}

func NewBluerockManager(client database.SQLXClient) *BluerockManager {
	log.Default().Println("Initializing BluerockManager with database client.")
	ourDbstore := NewBluerockDBStore(client)
	if err := EnsureSchema(&client, ourDbstore.Store.TableName); err != nil {
		log.Printf("EnsureSchema(%s) error: %v", ourDbstore.Store.TableName, err)
	}
	return &BluerockManager{
		DB: ourDbstore,
	}
}

func (b *BluerockManager) GetLatestBluerock() BluerockState {
	var latest, _ = b.DB.GetLatest()
	return latest
}

func (b *BluerockManager) GetLatest() (map[string]interface{}, error) {
	latest, err := b.DB.GetLatest()
	if err != nil {
		return nil, fmt.Errorf("failed to get latest Bluerock state: %w", err)
	}
	m, err := util.StructToMap(latest)
	if err != nil {
		return nil, fmt.Errorf("StructToMap failed: %w", err)
	}
	return m, nil
}

func (b *BluerockManager) GetLatestContext(ctx context.Context) (map[string]interface{}, error) {
	store, ok := b.DB.(interface {
		GetLatestContext(context.Context) (BluerockState, error)
	})
	if !ok {
		return b.GetLatest()
	}
	latest, err := store.GetLatestContext(ctx)
	if err != nil {
		return nil, fmt.Errorf("failed to get latest Bluerock state: %w", err)
	}
	result, err := util.StructToMap(latest)
	if err != nil {
		return nil, fmt.Errorf("StructToMap failed: %w", err)
	}
	return result, nil
}

func (b *BluerockManager) SaveData(rawData []byte) error { //unmarshal rawData into raw

	state, err := FromRawData(rawData)
	log.Println("Saving Bluerock state:", state)
	if err != nil {
		return err
	}
	return b.DB.SaveState(state)
}

func (b *BluerockManager) ParseData(rawData []byte) error {
	_, err := FromRawData(rawData)
	return err
}

func (b *BluerockManager) GetRange(start time.Time, end time.Time) ([]map[string]interface{}, error) {
	rows, err := b.DB.GetRange(start, end)
	if err != nil {
		return nil, err
	}
	return util.StructsToMaps(rows)
}

func (b *BluerockManager) GetRangeSampled(start time.Time, end time.Time, sample string, maxPoints int) ([]map[string]interface{}, error) {
	rows, err := b.DB.GetRangeSampled(start, end, sample, maxPoints)
	if err != nil {
		return nil, err
	}
	return util.StructsToMaps(rows)
}

func (b *BluerockManager) Coverage() (systemservice.Coverage, error) {
	return b.DB.Coverage()
}

func (b *BluerockManager) ValidateState(state *BluerockState) error {
	return nil
}
